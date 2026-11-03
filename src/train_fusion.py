"""Train and evaluate the CN / MCI / AD models.

  python src/train_fusion.py select     cross-validate on train + validation, choose models
  python src/train_fusion.py verify     leakage checks
  python src/train_fusion.py evaluate   fit chosen models, score the test set once

The test participants are only read by `evaluate`.
"""

import argparse
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from adni_features import CLASS_NAMES, ROOT, build_dataset

warnings.filterwarnings("ignore", category=FutureWarning)

RESULTS = ROOT / "results" / "improved"
MODELS = ROOT / "models" / "improved"
SEED = 42
REPEATS = 3
FOLDS = 5
LABELS = [0, 1, 2]

TIERS = {
    "restricted": "clinical_restricted",
    "cognitive": "clinical_cognitive",
    "inclusive": "clinical_inclusive",
}

# Test-set scores printed in notebooks/08_final_evaluation.ipynb
OLD_TEST_RESULTS = {
    "Majority baseline": (0.4521, 0.3333, 0.2076),
    "Genetic": (0.4255, 0.4631, 0.3831),
    "Clinical": (0.3989, 0.4108, 0.3967),
    "MRI": (0.4255, 0.4070, 0.4091),
    "Fusion": (0.4521, 0.4395, 0.4400),
}


# --------------------------------------------------------------------------
# Models. Imputation and scaling live inside each pipeline, so they are
# refitted on the training part of every fold.
# --------------------------------------------------------------------------

def impute():
    return SimpleImputer(strategy="median", keep_empty_features=True)


def algorithms():
    logistic = make_pipeline(
        impute(), StandardScaler(), LogisticRegression(C=0.01, max_iter=5000)
    )
    boosting = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=8,
        l2_regularization=5, random_state=SEED,
    )
    extra_trees = make_pipeline(
        impute(),
        ExtraTreesClassifier(400, min_samples_leaf=3, n_jobs=-1, random_state=SEED),
    )
    forest = make_pipeline(
        impute(),
        RandomForestClassifier(400, min_samples_leaf=3, n_jobs=-1, random_state=SEED),
    )
    svm = make_pipeline(
        impute(), StandardScaler(),
        CalibratedClassifierCV(SVC(C=1.0), ensemble=False, cv=5),
    )
    return {
        "logistic": logistic,
        "svm": svm,
        "boosting": boosting,
        "extra_trees": extra_trees,
        "random_forest": forest,
        "algorithm_average": VotingClassifier(
            [("lr", logistic), ("hgb", boosting), ("et", extra_trees)], voting="soft"
        ),
    }


def on_columns(columns, model):
    """Pipeline that sees only the named columns."""
    return make_pipeline(
        ColumnTransformer([("keep", "passthrough", list(columns))]), clone(model)
    )


def fuse(kind, parts):
    """Combine per-modality models. `parts` is a list of (name, model)."""
    if kind == "average":
        return VotingClassifier(parts, voting="soft")
    # The combiner is trained only on out-of-fold predictions of the parts.
    return StackingClassifier(
        parts,
        final_estimator=LogisticRegression(C=1.0, max_iter=5000),
        cv=StratifiedKFold(FOLDS, shuffle=True, random_state=SEED),
        stack_method="predict_proba",
    )


def build_combined(kind, modality_columns, modality_algorithms):
    """kind is 'stack', 'average' or the name of a single algorithm on all features."""
    available = algorithms()
    if kind in ("stack", "average"):
        return fuse(kind, [
            (name, on_columns(columns, available[modality_algorithms[name]]))
            for name, columns in modality_columns.items()
        ])
    pooled = [c for columns in modality_columns.values() for c in columns]
    return on_columns(pooled, available[kind])


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def scores(y, probabilities):
    predicted = probabilities.argmax(axis=1)
    return {
        "accuracy": accuracy_score(y, predicted),
        "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, average="macro", labels=LABELS),
        "macro_auc": roc_auc_score(y, probabilities, multi_class="ovr"),
    }


def cross_validate(model, X, y, repeats=REPEATS):
    rows = []
    for repeat in range(repeats):
        folds = StratifiedKFold(FOLDS, shuffle=True, random_state=repeat)
        probabilities = cross_val_predict(
            model, X, y, cv=folds, method="predict_proba"
        )
        rows.append(scores(y, probabilities))
    table = pd.DataFrame(rows)
    result = table.mean().to_dict()
    result["accuracy_sd"] = table["accuracy"].std(ddof=0)
    return result


def development_data():
    features, info, blocks = build_dataset()
    keep = info["split"] != "test"
    return features[keep], info.loc[keep, "label_id"].to_numpy(), blocks


# --------------------------------------------------------------------------
# Stage 1: selection
# --------------------------------------------------------------------------

def resnet_features(index):
    """Cached ResNet18 features from notebook 06 (train + validation only)."""
    parts = []
    for name in ("train", "validation"):
        with np.load(ROOT / "features" / "mri" / f"{name}_features.npz") as cache:
            parts.append(pd.DataFrame(cache["features"], index=cache["rids"]))
    table = pd.concat(parts).reindex(index)
    table.columns = [f"RESNET_{i}" for i in table.columns]
    return table


def run_select():
    RESULTS.mkdir(parents=True, exist_ok=True)
    X, y, blocks = development_data()
    print(f"Development participants: {len(X)}\n")
    log = []

    def record(stage, subject, method, model, data=X):
        result = {"stage": stage, "subject": subject, "method": method,
                  **cross_validate(model, data, y)}
        log.append(result)
        print(f"{stage:10s} {subject:20s} {method:18s} "
              f"acc {result['accuracy']:.3f} (sd {result['accuracy_sd']:.3f}) "
              f"bal {result['balanced_accuracy']:.3f} f1 {result['macro_f1']:.3f}",
              flush=True)
        return result["accuracy"]

    # Each modality alone
    chosen = {}
    for block, columns in blocks.items():
        results = {
            name: record("modality", block, name, on_columns(columns, model))
            for name, model in algorithms().items()
        }
        best = max(results, key=results.get)
        chosen[block] = {"algorithm": best, "cv_accuracy": results[best]}

    mri_block = max(("mri", "mri_icv"), key=lambda b: chosen[b]["cv_accuracy"])
    mri_model = on_columns(blocks[mri_block], algorithms()[chosen[mri_block]["algorithm"]])

    # Do the existing ResNet features add anything to FreeSurfer?
    resnet = resnet_features(X.index)
    with_resnet = pd.concat([X, resnet], axis=1)
    resnet_model = make_pipeline(
        ColumnTransformer([("keep", make_pipeline(
            StandardScaler(), PCA(50, random_state=SEED)), list(resnet.columns))]),
        LogisticRegression(C=0.01, max_iter=5000),
    )
    record("resnet", "resnet_only", "pca_logistic", resnet_model, with_resnet)
    pair = [("freesurfer", mri_model), ("resnet", resnet_model)]
    resnet_accuracy = max(
        record("resnet", "freesurfer+resnet", kind, fuse(kind, pair), with_resnet)
        for kind in ("stack", "average")
    )
    resnet_gain = resnet_accuracy - chosen[mri_block]["cv_accuracy"]
    print(f"ResNet gain over FreeSurfer alone: {resnet_gain:+.3f}\n")

    # Combined model for each tier
    tiers = {}
    for tier, clinical_block in TIERS.items():
        columns = {
            "mri": blocks[mri_block],
            "genetic": blocks["genetic"],
            "clinical": blocks[clinical_block],
        }
        algorithm_for = {
            "mri": chosen[mri_block]["algorithm"],
            "genetic": chosen["genetic"]["algorithm"],
            "clinical": chosen[clinical_block]["algorithm"],
        }
        results = {
            kind: record("combined", tier, kind,
                         build_combined(kind, columns, algorithm_for))
            for kind in ["stack", "average", *algorithms()]
        }
        best = max(results, key=results.get)
        tiers[tier] = {"method": best, "cv_accuracy": results[best],
                       "modality_algorithms": algorithm_for,
                       "clinical_block": clinical_block}

        # Contribution: how much accuracy is lost without each modality
        for removed in columns:
            rest = {k: v for k, v in columns.items() if k != removed}
            record("ablation", tier, f"without_{removed}",
                   build_combined(best, rest, algorithm_for))

    pd.DataFrame(log).to_csv(RESULTS / "cv_results.csv", index=False)
    selection = {
        "mri_block": mri_block,
        "modalities": chosen,
        "tiers": tiers,
        "resnet_gain": resnet_gain,
        "criterion": f"mean accuracy, {REPEATS}x{FOLDS}-fold CV on train+validation",
    }
    (RESULTS / "selection.json").write_text(json.dumps(selection, indent=2))
    print("\nChosen:", json.dumps(
        {"mri_block": mri_block,
         **{k: v["algorithm"] for k, v in chosen.items()},
         **{f"combined_{k}": v["method"] for k, v in tiers.items()}}, indent=2))


def chosen_models(blocks):
    """Unfitted final models, exactly as selected."""
    selection = json.loads((RESULTS / "selection.json").read_text())
    available = algorithms()
    mri = selection["mri_block"]
    models = {}
    for name, block in (("MRI", mri), ("Genetic", "genetic"),
                        ("Clinical", "clinical_inclusive")):
        algorithm = selection["modalities"][block]["algorithm"]
        models[name] = on_columns(blocks[block], available[algorithm])
    for tier, choice in selection["tiers"].items():
        columns = {"mri": blocks[mri], "genetic": blocks["genetic"],
                   "clinical": blocks[choice["clinical_block"]]}
        models[f"Combined ({tier})"] = build_combined(
            choice["method"], columns, choice["modality_algorithms"]
        )
    return models


# --------------------------------------------------------------------------
# Stage 2: leakage checks
# --------------------------------------------------------------------------

def run_verify():
    # build_dataset() already asserts the allowlist, unique IDs and saved splits.
    features, info, blocks = build_dataset()
    groups = {s: set(info.index[info["split"] == s])
              for s in ("train", "validation", "test")}
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if groups[a] & groups[b]:
                raise AssertionError(f"{a} and {b} share participants")
    print("Splits disjoint; every feature column is on the allowlist.")

    keep = info["split"] != "test"
    X, y = features[keep], info.loc[keep, "label_id"].to_numpy()
    majority = np.bincount(y).max() / len(y)
    model = chosen_models(blocks)["Combined (inclusive)"]
    report = {"majority_accuracy": majority}

    # Real information is destroyed by shuffling, so only leakage could score well.
    shuffled = [
        cross_validate(model, X, np.random.default_rng(s).permutation(y), repeats=1)
        for s in range(5)
    ]
    report["shuffled_labels_accuracy"] = float(np.mean([r["accuracy"] for r in shuffled]))
    report["shuffled_labels_balanced_accuracy"] = float(
        np.mean([r["balanced_accuracy"] for r in shuffled]))

    # Can the pattern of missing values alone predict the diagnosis?
    missing = X.isna().astype(float)
    missing = missing.loc[:, missing.nunique() > 1]
    pattern = cross_validate(algorithms()["boosting"], missing, y)
    report["missingness_only_accuracy"] = pattern["accuracy"]
    report["missingness_only_balanced_accuracy"] = pattern["balanced_accuracy"]

    print(json.dumps(report, indent=2))
    (RESULTS / "leakage_checks.json").write_text(json.dumps(report, indent=2))
    if report["shuffled_labels_balanced_accuracy"] > 0.38:
        raise AssertionError("Shuffled labels score above chance: possible leakage")
    print("Shuffled-label check passed.")


# --------------------------------------------------------------------------
# Stage 3: one-time test evaluation
# --------------------------------------------------------------------------

def bootstrap_interval(y, predicted, metric, draws=5000):
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(draws):
        rows = rng.integers(0, len(y), len(y))
        values.append(metric(y[rows], predicted[rows]))
    return np.percentile(values, [2.5, 97.5])


def run_evaluate():
    output = RESULTS / "test_results.csv"
    if output.exists():
        raise SystemExit(f"{output.name} already exists: the test set was already scored.")
    if not (RESULTS / "leakage_checks.json").exists():
        raise SystemExit("Run `verify` before `evaluate`.")
    MODELS.mkdir(parents=True, exist_ok=True)

    features, info, blocks = build_dataset()
    is_test = (info["split"] == "test").to_numpy()
    y = info["label_id"].to_numpy()
    y_test = y[is_test]

    rows = []
    predictions = info.loc[is_test, ["label"]].copy()
    matrices = {}
    for name, model in chosen_models(blocks).items():
        model.fit(features[~is_test], y[~is_test])
        probabilities = model.predict_proba(features[is_test])
        predicted = probabilities.argmax(axis=1)

        low, high = bootstrap_interval(y_test, predicted, accuracy_score)
        recalls = recall_score(y_test, predicted, average=None, labels=LABELS)
        rows.append({
            "model": name, **scores(y_test, probabilities),
            "accuracy_ci_low": low, "accuracy_ci_high": high,
            **{f"recall_{c}": r for c, r in zip(CLASS_NAMES, recalls)},
        })
        matrices[name] = confusion_matrix(y_test, predicted, labels=LABELS).tolist()

        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        predictions[f"{slug}_predicted"] = [CLASS_NAMES[i] for i in predicted]
        for i, c in enumerate(CLASS_NAMES):
            predictions[f"{slug}_prob_{c}"] = probabilities[:, i]
        joblib.dump(model, MODELS / f"{slug}.joblib")

    table = pd.DataFrame(rows)
    table.to_csv(output, index=False)
    predictions.to_csv(RESULTS / "test_predictions.csv")
    (RESULTS / "confusion_matrices.json").write_text(json.dumps(matrices, indent=2))
    pd.DataFrame(
        [(k, *v) for k, v in OLD_TEST_RESULTS.items()],
        columns=["model", "accuracy", "balanced_accuracy", "macro_f1"],
    ).to_csv(RESULTS / "old_test_results.csv", index=False)
    print(table.round(3).to_string(index=False))
    for name, matrix in matrices.items():
        print(name, matrix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "verify", "evaluate"])
    {"select": run_select, "verify": run_verify, "evaluate": run_evaluate}[
        parser.parse_args().stage
    ]()
