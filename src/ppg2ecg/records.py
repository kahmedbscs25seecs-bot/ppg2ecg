"""Common container returned by every dataset loader."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Record:
    subject_id: str  # "dalia_S1", "wesad_S2", "bidmc_01", "capno_0009", "pulsedb_<id>"
    dataset: str  # "dalia" | "wesad" | "bidmc" | "capno" | "pulsedb"
    domain: str  # "wrist" | "hospital"
    ppg: np.ndarray
    fs_ppg: float
    ecg: np.ndarray
    fs_ecg: float
    age: float  # NaN if unknown
    acc: np.ndarray | None = None  # [n, 3]
    fs_acc: float | None = None
    activity: np.ndarray | None = None  # string labels
    fs_activity: float | None = None
