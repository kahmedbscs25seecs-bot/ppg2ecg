"""WESAD loader (wrist BVP/ACC, chest ECG, 700 Hz condition label)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ppg2ecg.loaders import FS_ACC, FS_BVP, FS_ECG, flat, map_codes, read_pickle, subject_pickles
from ppg2ecg.records import Record

FS_LABEL = 700.0
LABELS = {1: "wesad_baseline", 2: "wesad_stress", 3: "wesad_amusement", 4: "wesad_meditation"}


def _read_age(path: Path) -> float:
    """Parse `Age: NN` from S{i}_readme.txt; NaN if absent."""
    readme = path.with_name(f"{path.stem}_readme.txt")
    if readme.exists():
        m = re.search(r"Age:\s*(\d+)", readme.read_text(errors="replace"))
        if m:
            return float(m.group(1))
    return float("nan")


def load_wesad(root: Path | str) -> list[Record]:
    records = []
    for i, path in subject_pickles(root):
        d = read_pickle(path)
        sig = d["signal"]
        records.append(Record(
            subject_id=f"wesad_S{i}", dataset="wesad", domain="wrist",
            ppg=flat(sig["wrist"]["BVP"]), fs_ppg=FS_BVP,
            ecg=flat(sig["chest"]["ECG"]), fs_ecg=FS_ECG,
            age=_read_age(path),
            acc=np.asarray(sig["wrist"]["ACC"], dtype=np.float64), fs_acc=FS_ACC,
            activity=map_codes(d["label"], LABELS), fs_activity=FS_LABEL,
        ))
    return records
