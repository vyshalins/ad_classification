"""Load the fitted models and turn user inputs into predictions.

This shared copy holds no participant records. demo_data.json has group averages and
the ranges needed by the form, taken from the table built by src/adni_features.py.
"""

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from adni_features import APOE, CLASS_NAMES, NEURO_EXAM  # noqa: E402

MODELS = ROOT / "models" / "improved"
DEMO_DATA = Path(__file__).with_name("demo_data.json")

GENOTYPES = ["2/2", "2/3", "2/4", "3/3", "3/4", "4/4"]
REFERENCE_GENOTYPE = "3/3"  # the most common genotype

TIERS = {
    "inclusive": {
        "label": "All clinical tests",
        "description": "Adds MMSE, FAQ and Logical Memory, which overlap with "
                       "how ADNI diagnoses were made.",
    },
    "cognitive": {
        "label": "Without diagnostic tests",
        "description": "Keeps the other cognitive tests and the neurological exam.",
    },
    "restricted": {
        "label": "No cognitive tests",
        "description": "MRI, APOE, age, sex and education only.",
    },
}


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    section: str
    low: float
    high: float
    unit: str = ""
    kind: str = "number"  # number, sex or finding
    required: bool = False
    decimals: int = 0
    group: str = ""       # fields sharing a group are explained together


def exam(name, label):
    return Field(name, label, "exam", 0, 1, kind="finding")


FIELDS = [
    Field("age", "Age", "person", 40, 110, "years", required=True),
    Field("education", "Education", "person", 0, 30, "years", required=True),
    Field("sex", "Sex", "person", 0, 1, kind="sex", required=True),
    Field("MMSE_MMSCORE", "MMSE", "diagnostic", 0, 30, "of 30"),
    Field("FAQ_FAQTOTAL", "Functional activities (FAQ)", "diagnostic", 0, 30, "of 30"),
    Field("LM_LIMMTOTAL", "Story recall, immediate", "diagnostic", 0, 25, "of 25",
          group="Story recall"),
    Field("LM_LDELTOTAL", "Story recall, delayed", "diagnostic", 0, 25, "of 25",
          group="Story recall"),
    Field("ADAS_TOTSCORE", "ADAS-Cog 11", "cognitive", 0, 70, "of 70", decimals=2,
          group="ADAS-Cog"),
    Field("ADAS_TOTAL13", "ADAS-Cog 13", "cognitive", 0, 85, "of 85", decimals=2,
          group="ADAS-Cog"),
    *[Field(f"NB_AVTOT{i}", f"Word list, trial {i}", "cognitive", 0, 15, "of 15",
            group="Word list learning") for i in range(1, 6)],
    Field("NB_AVTOTB", "Word list B", "cognitive", 0, 15, "of 15",
          group="Word list learning"),
    Field("NB_AVTOT6", "Word list, after list B", "cognitive", 0, 15, "of 15",
          group="Word list recall"),
    Field("NB_AVDEL30MIN", "Word list, after 30 min", "cognitive", 0, 15, "of 15",
          group="Word list recall"),
    Field("NB_AVDELTOT", "Word list, recognition", "cognitive", 0, 15, "of 15",
          group="Word list recall"),
    Field("NB_CATANIMSC", "Animals named", "cognitive", 0, 77, "words"),
    Field("NB_CATVEGESC", "Vegetables named", "cognitive", 0, 77, "words"),
    Field("NB_BNTTOTAL", "Boston Naming", "cognitive", 0, 30, "of 30"),
    Field("NB_TRAASCOR", "Trail Making A", "cognitive", 0, 150, "seconds",
          group="Trail Making"),
    Field("NB_TRABSCOR", "Trail Making B", "cognitive", 0, 300, "seconds",
          group="Trail Making"),
    Field("NB_DIGITSCOR", "Digit Symbol", "cognitive", 0, 93, "correct"),
    Field("NB_CLOCKSCOR", "Clock drawing", "cognitive", 0, 5, "of 5", group="Clock"),
    Field("NB_COPYSCOR", "Clock copying", "cognitive", 0, 5, "of 5", group="Clock"),
    exam("NXVISUAL", "Visual impairment"),
    exam("NXAUDITO", "Hearing impairment"),
    exam("NXTREMOR", "Tremor"),
    exam("NXCONSCI", "Level of consciousness"),
    exam("NXNERVE", "Cranial nerves"),
    exam("NXMOTOR", "Motor strength"),
    exam("NXFINGER", "Finger to nose"),
    exam("NXHEEL", "Heel to shin"),
    exam("NXSENSOR", "Sensation"),
    exam("NXTENDON", "Tendon reflexes"),
    exam("NXPLANTA", "Plantar reflexes"),
    exam("NXGAIT", "Gait"),
]
BY_NAME = {field.name: field for field in FIELDS}


class InvalidInput(ValueError):
    """Carries one message per field."""

    def __init__(self, errors):
        super().__init__("Some values need attention.")
        self.errors = errors


class Classifier:
    def __init__(self):
        missing = [t for t in TIERS if not (MODELS / f"combined_{t}.joblib").exists()]
        if missing:
            raise SystemExit(
                "Model files are missing from models/improved. Extract the zip file again."
            )
        self.models = {t: joblib.load(MODELS / f"combined_{t}.joblib") for t in TIERS}

        demo = json.loads(DEMO_DATA.read_text(encoding="utf-8"))
        self.blocks = demo["blocks"]
        self.scaling = demo["scaling"]
        self.reference = pd.Series(demo["reference"])
        self.observed_low = demo["observed_low"]
        self.observed_high = demo["observed_high"]
        self.typical = demo["typical"]
        if set(self.blocks["clinical_inclusive"]) != set(BY_NAME):
            raise RuntimeError("Form fields and model inputs differ")

        # Averages of whole groups, not real people.
        self.examples = demo["examples"]
        self.features = pd.DataFrame(
            [e["values"] for e in self.examples], columns=demo["columns"], dtype=float)

    # ---- unit conversion -------------------------------------------------

    def to_model(self, name, value):
        if name in self.scaling:
            mean, scale = self.scaling[name]
            return (value - mean) / scale
        return value

    def to_display(self, name, value):
        if pd.isna(value):
            return None
        if name in self.scaling:
            mean, scale = self.scaling[name]
            value = value * scale + mean
        return round(float(value), BY_NAME[name].decimals)

    # ---- description of the form -----------------------------------------

    def schema(self):
        return {
            "classes": CLASS_NAMES,
            "genotypes": GENOTYPES,
            "tiers": [
                {"id": tier, **text, "fields": self.blocks[f"clinical_{tier}"]}
                for tier, text in TIERS.items()
            ],
            "fields": [
                {
                    "name": f.name, "label": f.label, "section": f.section,
                    "low": f.low, "high": f.high, "unit": f.unit, "kind": f.kind,
                    "required": f.required,
                }
                for f in FIELDS
            ],
        }

    # ---- cases -----------------------------------------------------------

    def position(self, case_id):
        if not 1 <= case_id <= len(self.examples):
            raise KeyError(case_id)
        return case_id - 1

    def has_mri(self, row):
        return bool(row[self.blocks["mri"]].notna().any())

    def cases(self):
        rows = []
        for number, example in enumerate(self.examples, start=1):
            row = self.features.iloc[number - 1]
            rows.append({
                "id": number,
                "name": f"{example['name']}, "
                        f"{self.to_display('age', row['age']):g}",
                "has_mri": self.has_mri(row),
            })
        return rows

    def case(self, case_id):
        row = self.features.iloc[self.position(case_id)]
        genotype = next(g for g in GENOTYPES if row[f"APOE_{g.replace('/', '')}"] == 1)
        return {
            "id": case_id,
            "has_mri": self.has_mri(row),
            "genotype": genotype,
            "inputs": {f.name: self.to_display(f.name, row[f.name]) for f in FIELDS},
        }

    def diagnosis(self, case_id):
        return self.examples[self.position(case_id)]["group"]

    # ---- prediction ------------------------------------------------------

    def validate(self, inputs, genotype):
        errors = {}
        for name in set(inputs) - set(BY_NAME):
            errors[name] = "Unknown input."
        for field in FIELDS:
            value = inputs.get(field.name)
            if value is None:
                if field.required:
                    errors[field.name] = f"{field.label} is required."
            elif not math.isfinite(value) or not field.low <= value <= field.high:
                errors[field.name] = (
                    f"{field.label} must be between {field.low:g} and {field.high:g}."
                )
            elif field.kind != "number" and value not in (0, 1):
                errors[field.name] = f"{field.label} has an invalid choice."
        if genotype not in GENOTYPES:
            errors["genotype"] = "Choose an APOE genotype."
        if errors:
            raise InvalidInput(errors)

    @staticmethod
    def genotype_values(genotype):
        values = {f"APOE_{g.replace('/', '')}": float(g == genotype) for g in GENOTYPES}
        values["APOE4_COUNT"] = float(genotype.count("4"))
        return values

    def build_row(self, inputs, genotype, case_id=None):
        """One model-ready row. MRI measurements can only come from an example.

        ADNI holds some ADAS scores as 1.67 and others as 1.6699999570846558, and
        the trees can split between the two. An unedited value therefore uses the
        stored number, not the rounded one on screen.
        """
        row = pd.Series(np.nan, index=self.features.columns, dtype=float)
        stored = None
        if case_id is not None:
            stored = self.features.iloc[self.position(case_id)]
            mri = self.blocks["mri"]
            row[mri] = stored[mri]
        for field in FIELDS:
            value = inputs.get(field.name)
            if value is None:
                continue
            if stored is not None and value == self.to_display(field.name, stored[field.name]):
                row[field.name] = stored[field.name]
            else:
                row[field.name] = self.to_model(field.name, value)
        for name, value in self.genotype_values(genotype).items():
            row[name] = value
        return row

    def predict(self, tier, inputs, genotype, case_id=None, image=None):
        """image: an uploads.Upload, which takes the place of the MRI measurements."""
        self.validate(inputs, genotype)
        row = self.build_row(inputs, genotype, case_id)
        used = [BY_NAME[name] for name in self.blocks[f"clinical_{tier}"]]
        has_mri = self.has_mri(row) or image is not None

        groups = self.explanation_groups(row, used, genotype, image)
        table = pd.DataFrame([row] + [changed for *_, changed in groups])
        model = self.models[tier]
        answers = {name: part.predict_proba(table) for name, part in model.named_estimators_.items()}
        if image is not None:
            # Every row but the last, which shows the result with a typical MRI instead.
            answers["mri"][:-1] = image.probabilities
        probabilities = model.final_estimator_.predict_proba(np.hstack(list(answers.values())))
        predicted = int(probabilities[0].argmax())

        influences = [
            {"label": label, "value": value, "typical": typical,
             "change": float(probabilities[0, predicted] - probabilities[i, predicted])}
            for i, (label, value, typical, _) in enumerate(groups, start=1)
        ]
        influences.sort(key=lambda item: -abs(item["change"]))

        parts = []
        for name in ("mri", "genetic", "clinical"):
            available = has_mri or name != "mri"
            alone = answers[name][0]
            parts.append({
                "name": name,
                "available": available,
                "predicted": CLASS_NAMES[int(alone.argmax())] if available else None,
                "probabilities": self.named(alone) if available else None,
            })

        return {
            "tier": tier,
            "predicted": CLASS_NAMES[predicted],
            "probabilities": self.named(probabilities[0]),
            "modalities": parts,
            "influences": influences,
            "missing": [f.label for f in used if pd.isna(row[f.name])],
            "mri_missing": not has_mri,
            "warnings": [*(image.warnings if image else ()), *self.range_warnings(row, used)],
        }

    @staticmethod
    def named(values):
        return {name: float(v) for name, v in zip(CLASS_NAMES, values)}

    def explanation_groups(self, row, used, genotype, image=None):
        """(label, value, typical value, row with that group set to typical). MRI comes last."""
        members = {}
        for field in used:
            if pd.notna(row[field.name]):
                members.setdefault(field.group or field.label, []).append(field)

        groups = []
        for label, fields in members.items():
            changed = row.copy()
            for field in fields:
                changed[field.name] = self.reference[field.name]
            groups.append((
                label,
                ", ".join(self.describe(f, row[f.name]) for f in fields),
                ", ".join(self.describe(f, self.reference[f.name]) for f in fields),
                changed,
            ))

        changed = row.copy()
        for name, value in self.genotype_values(REFERENCE_GENOTYPE).items():
            changed[name] = value
        groups.append(("APOE genotype", genotype, REFERENCE_GENOTYPE, changed))

        if image is not None or self.has_mri(row):
            changed = row.copy()
            mri = self.blocks["mri"]
            changed[mri] = self.reference[mri]
            groups.append(
                ("MRI image", image.name, "measurements", changed) if image is not None else
                ("MRI measurements", f"{len(mri)} FreeSurfer values", "values", changed))
        return groups

    def describe(self, field, value):
        if field.kind == "sex":
            return "Female" if value == 1 else "Male"
        if field.kind == "finding":
            return "Finding" if value == 1 else "No finding"
        return f"{self.to_display(field.name, value):g}"

    def range_warnings(self, row, used):
        warnings = []
        for field in used:
            value = row[field.name]
            low, high = self.observed_low[field.name], self.observed_high[field.name]
            if pd.notna(value) and not low - 1e-9 <= value <= high + 1e-9:
                warnings.append(
                    f"{field.label} is outside the range the model was trained on "
                    f"({self.to_display(field.name, low):g} to "
                    f"{self.to_display(field.name, high):g})."
                )
        return warnings


assert set(NEURO_EXAM) <= set(BY_NAME) and len(APOE) == len(GENOTYPES) + 1
