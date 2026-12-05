"""Uploaded MRI pictures and scans. Held in memory only, and only the latest few."""

import base64
import io
import secrets
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock

import joblib
import numpy as np
from PIL import Image

from .inference import MODELS, InvalidInput  # also puts src on the path

from brain_image import (  # noqa: E402
    SLICES_PER_VIEW, VIEWS, Network, UnreadableImage, judge, read_upload, shrink,
)

MAX_BYTES = 300_000_000
KEPT = 32
WARNINGS = {
    "": (),
    "turned": ("This picture seems to be sideways or upside down. Turn it upright and add it "
               "again, or the result may be wrong.",),
    "unusual": ("This image looks different from the MRI scans the model learned from, so its "
                "result may be wrong.",),
}
NAMES = {"picture": "Uploaded picture", "scan": "Uploaded scan"}


@dataclass(frozen=True)
class Upload:
    kind: str                  # picture or scan
    probabilities: np.ndarray  # CN, MCI, AD
    estimates: np.ndarray      # (slices, 322)
    warnings: tuple = ()
    label: str = ""

    @property
    def name(self):
        return self.label or NAMES[self.kind]


class Uploads:
    def __init__(self):
        self.network = Network()
        self.classifiers = joblib.load(MODELS / "image_classifiers.joblib")
        self.kept = OrderedDict()
        self.lock = Lock()

    def add(self, data):
        try:
            kind, slices = read_upload(data)
        except UnreadableImage as error:
            raise InvalidInput({"image": str(error)}) from error

        with self.lock:  # one at a time: the network uses every core
            images = np.stack([shrink(s) for s in slices])
            estimates, hidden = self.network.measure(images)
            verdict = judge(self.network, images, hidden)
        if verdict == "other":
            raise InvalidInput({"image": "This does not look like a brain MRI. Use a T1-weighted "
                                         "slice or scan of the head."})
        probabilities = self.classifiers[kind].predict_proba(estimates.mean(axis=0)[None])[0]
        key = secrets.token_urlsafe(12)
        with self.lock:
            self.kept[key] = Upload(kind, probabilities, estimates, WARNINGS[verdict])
            while len(self.kept) > KEPT:
                self.kept.popitem(last=False)

        middle = SLICES_PER_VIEW // 2
        shown = [("", slices[0])] if kind == "picture" else [
            (view, slices[v * SLICES_PER_VIEW + middle]) for v, view in enumerate(VIEWS)]
        return {
            "id": key,
            "kind": kind,
            "warnings": WARNINGS[verdict],
            "previews": [{"view": view, "src": as_data_url(image)} for view, image in shown],
        }

    def get(self, key):
        with self.lock:
            if key not in self.kept:
                raise InvalidInput({"image": "This image is no longer in memory. Add it again."})
            self.kept.move_to_end(key)
            return self.kept[key]

    def combine(self, keys):
        items = [self.get(key) for key in keys]
        if len(items) == 1:
            return items[0]
        all_estimates = np.concatenate([item.estimates for item in items], axis=0)
        kind = "scan" if len(all_estimates) >= 3 else "picture"
        probabilities = self.classifiers[kind].predict_proba(all_estimates.mean(axis=0)[None])[0]
        warnings = tuple(dict.fromkeys(w for item in items for w in item.warnings))
        return Upload(
            kind, probabilities, all_estimates, warnings,
            label=f"{len(items)} uploaded images",
        )


def as_data_url(pixels):
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
