"""PPG-DaLiA loader (wrist BVP/ACC, chest ECG, 4 Hz activity)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ppg2ecg.loaders import FS_ACC, FS_BVP, FS_ECG, flat, map_codes, read_pickle, subject_pickles
from ppg2ecg.records import Record

FS_ACTIVITY = 4.0
ACTIVITY_NAMES = ["transient", "sitting", "stairs", "table_soccer", "cycling",
                  "driving", "lunch", "walking", "working"]
ACTIVITY_LABELS = dict(enumerate(ACTIVITY_NAMES))


def load_dalia(root: Path | str) -> list[Record]:
    records = []
    for i, path in subject_pickles(root):
        d = read_pickle(path)
        sig = d["signal"]
        records.append(Record(
            subject_id=f"dalia_S{i}", dataset="dalia", domain="wrist",
            ppg=flat(sig["wrist"]["BVP"]), fs_ppg=FS_BVP,
            ecg=flat(sig["chest"]["ECG"]), fs_ecg=FS_ECG,
            age=float(d["questionnaire"]["AGE"]),
            acc=np.asarray(sig["wrist"]["ACC"], dtype=np.float64), fs_acc=FS_ACC,
            activity=map_codes(d["activity"], ACTIVITY_LABELS), fs_activity=FS_ACTIVITY,
        ))
    return records
