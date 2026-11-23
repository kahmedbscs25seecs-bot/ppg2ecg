"""PulseDB loader (ICU/OR segments: ECG, PPG, ABP at 125 Hz, 10 s each).

Assumed layout: MATLAB v7.3 (HDF5) file with a top-level group `Subset`.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from ppg2ecg.records import Record

# VERIFY against a real PulseDB file (plan Task 5 Step 1)
GROUP = "Subset"
SIGNALS_KEY = "Signals"  # [N, 3, 1250], or [1250, 3, N] as h5py may present it
SUBJECT_KEY = "Subject"
AGE_KEY = "Age"
SOURCE_KEY = "Source"  # per-segment source string; not used by the loader yet
ECG_CH, PPG_CH, ABP_CH = 0, 1, 2
N_CHANNELS = 3
SEG_LEN = 1250
FS = 125.0

AGE_GROUP_EDGES = (40.0, 65.0)  # groups: <40, 40-65, 65+


def _decode_subjects(f: h5py.File, ds: h5py.Dataset) -> list[str]:
    """Per-segment subject IDs as str.

    Handles plain byte/str arrays, arrays of HDF5 object references to MATLAB
    char data (uint16 code units), and MATLAB char matrices stored [len, N].
    """
    raw = ds[()]
    if raw.dtype == object and h5py.check_ref_dtype(ds.dtype) is not None:
        return ["".join(chr(c) for c in np.asarray(f[ref][()]).reshape(-1)) for ref in raw.reshape(-1)]
    if raw.dtype.kind in "iuf" and raw.ndim == 2:  # char matrix, one column per segment
        mat = raw if raw.shape[0] <= raw.shape[1] else raw.T
        return ["".join(chr(int(c)) for c in col) for col in mat.T]
    return [x.decode() if isinstance(x, bytes) else str(x) for x in raw.reshape(-1)]


def _is_transposed(shape: tuple[int, ...]) -> bool:
    if len(shape) == 3 and shape[1] == N_CHANNELS and shape[2] == SEG_LEN:
        return False
    if len(shape) == 3 and shape[0] == SEG_LEN and shape[1] == N_CHANNELS:
        return True
    raise ValueError(f"unexpected PulseDB Signals shape {shape}; expected [N,3,{SEG_LEN}]")


def _age_group(age: float) -> int:
    if np.isnan(age):
        return 1  # unknown age: treat as the middle group
    return int(np.searchsorted(AGE_GROUP_EDGES, age, side="right"))


def _select_subjects(subject_age: dict[str, float], max_subjects: int, seed: int) -> list[str]:
    """Round-robin over age groups, shuffled within each group."""
    rng = np.random.default_rng(seed)
    groups: list[list[str]] = [[], [], []]
    for sid, age in subject_age.items():
        groups[_age_group(age)].append(sid)
    for g in groups:
        rng.shuffle(g)
    chosen: list[str] = []
    while len(chosen) < max_subjects and any(groups):
        for g in groups:
            if g and len(chosen) < max_subjects:
                chosen.append(g.pop())
    return chosen


def load_pulsedb(root: Path | str, max_subjects: int = 800,
                 max_segments_per_subject: int = 20, seed: int = 42) -> list[Record]:
    files = sorted(Path(root).rglob("*.mat"))
    if not files:
        raise FileNotFoundError(f"no PulseDB files (*.mat) found under {root}")

    # Pass 1: index segments per subject without loading signals.
    segments: dict[str, list[tuple[Path, int]]] = {}
    subject_age: dict[str, float] = {}
    for path in files:
        with h5py.File(path, "r") as f:
            g = f[GROUP]
            ids = _decode_subjects(f, g[SUBJECT_KEY])
            ages = np.asarray(g[AGE_KEY][()], dtype=np.float64).reshape(-1)
            for i, sid in enumerate(ids):
                if sid not in segments:
                    subject_age[sid] = float(ages[i])  # first segment decides the age group
                    segments[sid] = []
                if len(segments[sid]) < max_segments_per_subject:
                    segments[sid].append((path, i))

    # Pass 2: read only the selected segments.
    chosen = _select_subjects(subject_age, max_subjects, seed)
    wanted: dict[Path, list[tuple[str, int]]] = {}
    for sid in chosen:
        for path, i in segments[sid]:
            wanted.setdefault(path, []).append((sid, i))
    records = []
    for path in files:
        with h5py.File(path, "r") as f:
            g = f[GROUP]
            sigs = g[SIGNALS_KEY]
            transposed = _is_transposed(sigs.shape)
            ages = np.asarray(g[AGE_KEY][()], dtype=np.float64).reshape(-1)
            for sid, i in wanted.get(path, []):
                seg = sigs[:, :, i].T if transposed else sigs[i]
                records.append(Record(
                    subject_id=f"pulsedb_{sid}", dataset="pulsedb", domain="hospital",
                    ppg=np.asarray(seg[PPG_CH], dtype=np.float64), fs_ppg=FS,
                    ecg=np.asarray(seg[ECG_CH], dtype=np.float64), fs_ecg=FS,
                    age=float(ages[i]),
                ))
    return records
