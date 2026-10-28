"""Build the participant-level feature table for CN / MCI / AD classification.

Sources (all already in data/raw):
  dataset.zip     FreeSurfer 7 regional measures (UCSFFSX7)
  ADNIMERGE.zip   ADNIMERGE2 R package: NEUROBAT, ADAS, MMSE, FAQ
  data/processed  existing cohort, participant splits, APOE, demographics, neuro exam

CDR, diagnosis fields, study phase, site and participant IDs are never features.
"""

import bz2
import re
import struct
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

WINDOW_DAYS = 90
CLASS_NAMES = ["CN", "MCI", "AD"]

DEMOGRAPHICS = ["age", "education", "sex"]
NEURO_EXAM = [
    "NXVISUAL", "NXAUDITO", "NXTREMOR", "NXCONSCI", "NXNERVE", "NXMOTOR",
    "NXFINGER", "NXHEEL", "NXSENSOR", "NXTENDON", "NXPLANTA", "NXGAIT",
]
APOE = ["APOE_22", "APOE_23", "APOE_24", "APOE_33", "APOE_34", "APOE_44", "APOE4_COUNT"]

# Neuropsychological tests that are not ADNI enrolment criteria.
NEUROBAT = [
    "CLOCKSCOR", "COPYSCOR", "AVTOT1", "AVTOT2", "AVTOT3", "AVTOT4", "AVTOT5",
    "AVTOT6", "AVTOTB", "AVDEL30MIN", "AVDELTOT", "CATANIMSC", "CATVEGESC",
    "TRAASCOR", "TRABSCOR", "DIGITSCOR", "BNTTOTAL",
]
ADAS = ["TOTSCORE", "TOTAL13"]

# Close to the diagnostic process: used only in the clinical-inclusive tier.
LOGICAL_MEMORY = ["LIMMTOTAL", "LDELTOTAL"]
MMSE = ["MMSCORE"]
FAQ = ["FAQTOTAL"]

FREESURFER_PATTERN = re.compile(r"ST\d+(SV|CV|TA|SA|TS)$")
INTRACRANIAL_VOLUME = "ST10CV"

ALLOWED = re.compile(
    r"^(FS_ST\d+(SV|CV|TA|SA|TS)"
    r"|FSN_ST\d+(SV|CV)"
    r"|APOE_\d\d|APOE4_COUNT"
    r"|" + "|".join(DEMOGRAPHICS + NEURO_EXAM) +
    r"|NB_(" + "|".join(NEUROBAT) + ")"
    r"|ADAS_(" + "|".join(ADAS) + ")"
    r"|LM_(" + "|".join(LOGICAL_MEMORY) + ")"
    r"|MMSE_MMSCORE|FAQ_FAQTOTAL)$"
)


# --------------------------------------------------------------------------
# Reading .rda files without R
# --------------------------------------------------------------------------

def read_rda(raw):
    """Read the first object of a bzip2-compressed XDR .rda file as a DataFrame."""
    buf = bz2.decompress(raw)
    if buf[:7] != b"RDX3\nX\n" and buf[:7] != b"RDX2\nX\n":
        raise ValueError("Unsupported .rda format")
    pos = 7
    refs = []

    def integer():
        nonlocal pos
        value = struct.unpack_from(">i", buf, pos)[0]
        pos += 4
        return value

    version = integer()
    integer()
    integer()
    if version == 3:
        encoding_length = integer()  # advances pos, so it must run first
        pos += encoding_length

    def first(value):
        return value[0] if isinstance(value, tuple) else value

    def item():
        nonlocal pos
        flags = integer()
        kind, has_attr, has_tag = flags & 255, flags & 512, flags & 1024

        if kind in (254, 253, 242, 241, 250, 251, 252, 247, 248):
            return None
        if kind == 255:
            return refs[((flags >> 8) or integer()) - 1]
        if kind == 1:
            name = item()
            refs.append(name)
            return name
        if kind == 249:
            integer()
            names = [item() for _ in range(integer())]
            refs.append(names)
            return names
        if kind == 4:
            refs.append("environment")
            integer()
            for _ in range(4):
                item()
            return "environment"
        if kind in (2, 3, 5, 6):
            pairs = []
            while True:
                if has_attr:
                    item()
                tag = item() if has_tag else None
                pairs.append((tag, item()))
                flags = integer()
                kind, has_attr, has_tag = flags & 255, flags & 512, flags & 1024
                if kind != 2:
                    pos -= 4
                    item()
                    return pairs
        if kind == 9:
            length = integer()
            if length == -1:
                return None
            text = buf[pos:pos + length].decode("utf-8", "replace")
            pos += length
            return text
        if kind == 238:
            item()
            state = item()
            item()
            return state

        length = integer()
        if kind in (10, 13):
            values = np.frombuffer(buf, ">i4", length, pos).astype(float)
            values[values == -2147483648] = np.nan
            pos += 4 * length
        elif kind == 14:
            values = np.frombuffer(buf, ">f8", length, pos).astype(float)
            pos += 8 * length
        elif kind in (16, 19, 20):
            values = [item() for _ in range(length)]
        else:
            raise ValueError(f"Unsupported R type {kind}")

        attributes = dict(item()) if has_attr else {}
        if kind == 19 and "names" in attributes:
            return pd.DataFrame(
                {k: first(v) for k, v in zip(first(attributes["names"]), values)}
            )
        if "levels" in attributes:
            levels = first(attributes["levels"])
            return [None if np.isnan(v) else levels[int(v) - 1] for v in values]
        if "Date" in str(attributes.get("class", "")):
            return pd.to_datetime(pd.Series(values), unit="D")
        return values

    return item()[0][1]


def load_adnimerge2(tables):
    found = {}
    with zipfile.ZipFile(RAW / "ADNIMERGE.zip") as archive:
        with archive.open("ADNIMERGE2.tar.gz") as stream:
            with tarfile.open(fileobj=stream, mode="r|gz") as tar:
                for member in tar:
                    path = Path(member.name)
                    if path.suffix == ".rda" and path.stem in tables:
                        found[path.stem] = read_rda(tar.extractfile(member).read())
    missing = set(tables) - set(found)
    if missing:
        raise FileNotFoundError(f"Tables not found in ADNIMERGE2: {sorted(missing)}")
    return found


# --------------------------------------------------------------------------
# Date matching
# --------------------------------------------------------------------------

def nearest_within_window(anchor, records, date_column, columns, prefix):
    """For each participant take the closest non-missing value within the window.

    `anchor` has columns RID and anchor_date. Negative values are ADNI missing codes.
    """
    records = records[["RID", date_column] + columns].copy()
    records["RID"] = pd.to_numeric(records["RID"], errors="coerce")
    records["record_date"] = pd.to_datetime(records[date_column], errors="coerce")
    for column in columns:
        values = pd.to_numeric(records[column], errors="coerce")
        records[column] = values.where(values >= 0)
    records = records.copy()  # defragment

    merged = anchor.merge(records, on="RID", how="inner")
    merged["gap"] = (merged["record_date"] - merged["anchor_date"]).dt.days.abs()
    merged = merged[merged["gap"] <= WINDOW_DAYS]
    nearest = merged.sort_values(["RID", "gap"]).groupby("RID")[columns].first()
    return nearest.add_prefix(prefix)


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def build_dataset():
    """Return (features, info, blocks), indexed by RID.

    features  numeric feature table (missing values left as NaN)
    info      label, label_id, split
    blocks    dict of block name -> feature column names
    """
    cohort = pd.read_csv(
        PROCESSED / "master_cohort.csv", parse_dates=["scan_date", "dx_date"]
    )
    manifest = pd.read_csv(PROCESSED / "training_manifest.csv").set_index("RID")
    info = manifest[["label", "label_id", "split"]].copy()

    # Existing features; undo the constant fill of missing neuro exam values.
    existing = manifest[APOE + DEMOGRAPHICS + NEURO_EXAM].astype(float)
    for column in NEURO_EXAM:
        existing[column] = existing[column].where(manifest[f"{column}_missing"] == 0)

    # FreeSurfer, matched to the MRI scan date
    with zipfile.ZipFile(RAW / "dataset.zip") as archive:
        name = next(n for n in archive.namelist() if "UCSFFSX7" in n)
        with archive.open(name) as handle:
            freesurfer = pd.read_csv(handle, low_memory=False)
    regions = [c for c in freesurfer.columns if FREESURFER_PATTERN.match(c)]
    scan_anchor = cohort[["RID", "scan_date"]].rename(columns={"scan_date": "anchor_date"})
    mri = nearest_within_window(scan_anchor, freesurfer, "EXAMDATE", regions, "FS_")
    mri = mri.reindex(info.index)

    # Drop mostly empty regions, judged on development participants only
    development = info["split"] != "test"
    mri = mri.loc[:, mri[development].notna().mean() > 0.5]

    # Same measures with volumes expressed relative to intracranial volume
    volume = mri[f"FS_{INTRACRANIAL_VOLUME}"]
    volumes = [c for c in mri.columns if c.endswith(("SV", "CV"))]
    relative = mri[volumes].div(volume.where(volume > 0), axis=0) * 1000
    relative.columns = [c.replace("FS_", "FSN_") for c in volumes]
    relative = relative.drop(columns=f"FSN_{INTRACRANIAL_VOLUME}")

    # Cognitive tests, matched to the diagnosis date
    tables = load_adnimerge2(["NEUROBAT", "ADAS", "MMSE", "FAQ"])
    dx_anchor = cohort[["RID", "dx_date"]].rename(columns={"dx_date": "anchor_date"})

    def cognitive(table, columns, prefix):
        matched = nearest_within_window(
            dx_anchor, tables[table], "VISDATE", columns, prefix
        )
        return matched.reindex(info.index)

    neurobat = cognitive("NEUROBAT", NEUROBAT, "NB_")
    adas = cognitive("ADAS", ADAS, "ADAS_")
    memory = cognitive("NEUROBAT", LOGICAL_MEMORY, "LM_")
    mmse = cognitive("MMSE", MMSE, "MMSE_")
    faq = cognitive("FAQ", FAQ, "FAQ_")

    features = pd.concat(
        [mri, relative, existing, neurobat, adas, memory, mmse, faq], axis=1
    ).astype(float)

    other_mri = [c for c in mri.columns if c not in volumes]
    psychometric = list(neurobat) + list(adas)
    near_diagnostic = list(memory) + list(mmse) + list(faq)
    blocks = {
        "mri": list(mri.columns),
        "mri_icv": other_mri + list(relative.columns),
        "genetic": APOE,
        "clinical_restricted": DEMOGRAPHICS,
        "clinical_cognitive": DEMOGRAPHICS + NEURO_EXAM + psychometric,
        "clinical_inclusive":
            DEMOGRAPHICS + NEURO_EXAM + psychometric + near_diagnostic,
    }
    check_features(features, info)
    return features, info, blocks


def check_features(features, info):
    """Fail loudly if an excluded field or a split problem gets through."""
    unexpected = [c for c in features.columns if not ALLOWED.match(c)]
    if unexpected:
        raise AssertionError(f"Columns not on the allowlist: {unexpected}")
    if not features.columns.is_unique:
        raise AssertionError("Duplicate feature columns")
    if not info.index.is_unique:
        raise AssertionError("A participant appears more than once")
    if not features.index.equals(info.index):
        raise AssertionError("Features and labels are misaligned")

    saved = pd.read_csv(PROCESSED / "splits" / "dataset_splits.csv").set_index("RID")
    if not saved.index.is_unique or set(saved.index) != set(info.index):
        raise AssertionError("Split file does not match the cohort")
    if not (saved["split"].reindex(info.index) == info["split"]).all():
        raise AssertionError("Splits differ from dataset_splits.csv")


if __name__ == "__main__":
    X, y, groups = build_dataset()
    print("Participants:", len(X), "| features:", X.shape[1])
    print(pd.crosstab(y["split"], y["label"]))
    for block, columns in groups.items():
        has_any = X[columns].notna().any(axis=1).mean()
        print(f"{block:22s} {len(columns):4d} columns | any value {has_any:.1%} "
              f"| cells present {X[columns].notna().mean().mean():.1%}")
