"""Train the model that reads an uploaded MRI picture or scan.

  python src/train_image.py crossfit   estimate FreeSurfer measurements out of fold (about 30 min)
  python src/train_image.py fit        train the final network and classifiers
  python src/train_image.py evaluate   score the test set once

A network looks at one slice and estimates the 322 FreeSurfer measurements. A logistic
regression turns the estimates into CN / MCI / AD probabilities. These stand in for the
MRI model's probabilities inside the saved combined models, which do not change.

Needs torch and torchvision. The app itself does not: src/brain_image.py runs the network
with numpy. Test participants are only read by `evaluate`.
"""

import argparse
import json

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from adni_features import ROOT, build_dataset
from brain_image import INPUT_SIZE, NETWORK, SLICES_PER_VIEW, VIEWS, Network, shrink, tidy
from train_fusion import MODELS, RESULTS, TIERS, bootstrap_interval, scores, accuracy_score

SLICES = ROOT / "data" / "processed" / "mri" / "slices"
ESTIMATES = ROOT / "data" / "processed" / "mri" / "image_estimates.npz"
EPOCHS = 10
BATCH = 64
PER_PERSON = len(VIEWS) * SLICES_PER_VIEW
MIDDLE = {view: v * SLICES_PER_VIEW + SLICES_PER_VIEW // 2 for v, view in enumerate(VIEWS)}


def load(split):
    features, info, blocks = build_dataset()
    keep = (info["split"] == "test") if split == "test" else (info["split"] != "test")
    features, info = features[keep], info[keep]
    slices = np.zeros((len(info), PER_PERSON, INPUT_SIZE, INPUT_SIZE), np.uint8)
    for i, rid in enumerate(info.index):
        with np.load(SLICES / f"RID_{rid}.npz") as archive:
            images = archive["images"].reshape(PER_PERSON, *archive["images"].shape[-2:])
        slices[i] = [shrink(tidy(image)) for image in images]
    return features, info["label_id"].to_numpy(), blocks, slices


# ---- network ---------------------------------------------------------------

def train_network(slices, measurements, y):
    """Returns the network and the mean and spread that undo its scaling."""
    import torch
    import torch.nn.functional as F
    import torchvision

    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    mean = np.nanmean(measurements, axis=0)
    spread = np.nanstd(measurements, axis=0) + 1e-6
    scaled = (measurements - mean) / spread
    known = torch.from_numpy(~np.isnan(scaled)).float()
    target = torch.from_numpy(np.nan_to_num(scaled).astype(np.float32)).clamp(-4, 4)
    labels = torch.from_numpy(y.copy())
    images = torch.from_numpy(slices)

    class Net(torch.nn.Module):
        def __init__(self, outputs):
            super().__init__()
            self.body = torchvision.models.resnet18(weights="IMAGENET1K_V1")
            self.body.fc = torch.nn.Identity()
            self.drop = torch.nn.Dropout(0.3)
            self.measure = torch.nn.Linear(512, outputs)
            self.diagnose = torch.nn.Linear(512, 3)  # a training aid, not used later

        def forward(self, x):
            x = (x.repeat(1, 3, 1, 1) / 255 - 0.45) / 0.225
            hidden = self.drop(self.body(x))
            return self.measure(hidden), self.diagnose(hidden)

    def vary(x):
        """Small turns, shifts, zooms, mirroring and brightness changes."""
        n = len(x)
        turn = (torch.rand(n) - 0.5) * 0.25
        zoom = 1 + (torch.rand(n) - 0.5) * 0.16
        mirror = torch.where(torch.rand(n) < 0.5, -1.0, 1.0)
        shift = (torch.rand(n, 2) - 0.5) * 0.12
        c, s = torch.cos(turn) * zoom, torch.sin(turn) * zoom
        grid = torch.stack([torch.stack([c * mirror, -s, shift[:, 0]], 1),
                            torch.stack([s * mirror, c, shift[:, 1]], 1)], 1).to(device)
        x = F.grid_sample(x, F.affine_grid(grid, x.shape, align_corners=False),
                          align_corners=False)
        gamma = torch.exp((torch.rand(n, 1, 1, 1) - 0.5) * 0.6).to(device)
        gain = (0.85 + 0.3 * torch.rand(n, 1, 1, 1)).to(device)
        return ((x / 255).clamp(0, 1) ** gamma * 255 * gain).clamp(0, 255)

    net = Net(measurements.shape[1]).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.05)
    order = np.array([(i, k) for i in range(len(y)) for k in range(PER_PERSON)])
    steps = EPOCHS * (len(order) // BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, 6e-4, total_steps=steps + 1, pct_start=0.2)
    for _ in range(EPOCHS):
        net.train()
        rng.shuffle(order)
        for start in range(0, len(order) - BATCH + 1, BATCH):
            who, which = order[start:start + BATCH].T
            x = vary(images[who, which].float()[:, None].to(device))
            measured, diagnosed = net(x)
            weight = known[who].to(device)
            loss = ((measured - target[who].to(device)) ** 2 * weight).sum() / weight.sum()
            loss = loss + 0.15 * F.cross_entropy(
                diagnosed, labels[who].to(device), label_smoothing=0.1)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
    return net.eval().cpu(), mean, spread


def predict_network(net, slices, mean, spread):
    import torch
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = net.to(device)
    out = np.zeros((*slices.shape[:2], len(mean)), np.float32)
    with torch.no_grad():
        for i, images in enumerate(slices):
            x = torch.from_numpy(images).float()[:, None].to(device)
            out[i] = net(x)[0].cpu().numpy() * spread + mean
    return out


# ---- stages ----------------------------------------------------------------

def classifiers(estimates, y):
    """One model for a whole scan (average of its slices), one for a single picture."""
    def logistic(c):
        return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))
    return {
        "scan": logistic(0.01).fit(estimates.mean(axis=1), y),
        "picture": logistic(0.003).fit(
            estimates.reshape(-1, estimates.shape[-1]), np.repeat(y, PER_PERSON)),
    }


def views_of(estimates):
    """(name, classifier, inputs) for each way an image can arrive."""
    yield "scan", "scan", estimates.mean(axis=1)
    for view, position in MIDDLE.items():
        yield f"picture_{view}", "picture", estimates[:, position]


def run_crossfit():
    features, y, blocks, slices = load("development")
    measurements = features[blocks["mri"]].to_numpy(np.float32)
    folds = np.zeros(len(y), int)
    for k, (_, held) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(y, y)):
        folds[held] = k
    estimates = np.zeros((len(y), PER_PERSON, measurements.shape[1]), np.float32)
    for k in range(5):
        learn = folds != k
        network = train_network(slices[learn], measurements[learn], y[learn])
        estimates[~learn] = predict_network(network[0], slices[~learn], *network[1:])
        print(f"fold {k + 1} of 5 done", flush=True)
    np.savez_compressed(ESTIMATES, estimates=estimates, folds=folds, rids=features.index)

    print("\nCross-validated, development participants:")
    probabilities = {}
    for k in range(5):
        models = classifiers(estimates[folds != k], y[folds != k])
        for name, model, inputs in views_of(estimates[folds == k]):
            probabilities.setdefault(name, np.zeros((len(y), 3)))[folds == k] = (
                models[model].predict_proba(inputs))
    for name, p in probabilities.items():
        print(name, {key: round(float(v), 3) for key, v in scores(y, p).items()})


def run_fit():
    features, y, blocks, slices = load("development")
    with np.load(ESTIMATES) as saved:
        assert (saved["rids"] == features.index).all()
        estimates = saved["estimates"]
    models = classifiers(estimates, y)

    net, mean, spread = train_network(
        slices, features[blocks["mri"]].to_numpy(np.float32), y)
    Network.export(net, mean, spread, slices, NETWORK)

    # The numpy version must agree with torch.
    exact = predict_network(net, slices[:20], mean, spread)
    light, _ = Network(NETWORK).measure(slices[:20].reshape(-1, INPUT_SIZE, INPUT_SIZE))
    difference = np.abs(light.reshape(exact.shape) - exact) / spread
    print(f"numpy against torch: typical difference {np.median(difference):.4f}, "
          f"largest {difference.max():.4f} standard deviations")
    joblib.dump(models, MODELS / "image_classifiers.joblib")


def run_evaluate():
    output = RESULTS / "image_results.json"
    if output.exists():
        raise SystemExit(f"{output.name} already exists: the test set was already scored.")
    features, y, _, slices = load("test")
    estimates, _ = Network(NETWORK).measure(slices.reshape(-1, INPUT_SIZE, INPUT_SIZE))
    estimates = estimates.reshape(len(y), PER_PERSON, -1)
    models = joblib.load(MODELS / "image_classifiers.joblib")
    combined = {t: joblib.load(MODELS / f"combined_{t}.joblib") for t in TIERS}

    rows = []

    def record(source, model, p):
        low, high = bootstrap_interval(y, p.argmax(axis=1), accuracy_score)
        rows.append({"source": source, "model": model, **scores(y, p),
                     "accuracy_ci_low": low, "accuracy_ci_high": high})
        print(source, model, round(rows[-1]["accuracy"], 3), round(rows[-1]["macro_auc"], 3))

    others = {t: [m.named_estimators_[n].predict_proba(features) for n in ("genetic", "clinical")]
              for t, m in combined.items()}
    sources = {name: models[model].predict_proba(x) for name, model, x in views_of(estimates)}
    for name, p in sources.items():
        record(name, "alone", p)
        for tier, model in combined.items():
            record(name, tier, model.final_estimator_.predict_proba(np.hstack([p, *others[tier]])))
    blank = features.copy()
    blank[[c for c in blank.columns if c.startswith("FS")]] = np.nan
    for tier, model in combined.items():
        record("none", tier, model.predict_proba(blank))
    output.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["crossfit", "fit", "evaluate"])
    {"crossfit": run_crossfit, "fit": run_fit, "evaluate": run_evaluate}[
        parser.parse_args().stage
    ]()
