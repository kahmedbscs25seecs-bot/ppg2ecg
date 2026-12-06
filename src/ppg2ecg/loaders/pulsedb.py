"""PulseDB loader (ICU/OR segments: ECG, PPG, ABP at 125 Hz, 10 s each).

Assumed layout: MATLAB v7.3 (HDF5) file with a top-level group `Subset`.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from ppg2ecg.records import Record

# Verified 2026-12 against VitalDB_AAMI_Test_Subset.mat (Kaggle "PulseDB Supplementary Subsets"):
# Subset/Signals (1250, 3, N) float64, Subset/Subject (1, N) MATLAB cellstr refs, Subset/Age (1, N).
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


def _matlab_string(f: h5py.File, ref) -> str:
    """One MATLAB char array stored behind an HDF5 object reference.

    MATLAB v7.3 saves a cell array of strings as a list of references into the hidden
    '#refs#' group; each target holds the characters as uint16 codes, e.g. (9, 1).
    """
    codes = np.asarray(f[ref][()]).reshape(-1)
    return "".join(chr(int(c)) for c in codes)


def _decode_subjects(ds: h5py.Dataset) -> list[str]:
    """Per-segment subject IDs as str.

    Supported: 1-D byte/str arrays, 1-D numeric arrays, MATLAB cell arrays of strings
    (object references, as in the real PulseDB VitalDB subset files), and 2-D arrays
    with one singleton dimension (squeezed). Anything else is rejected.
    """
    raw = ds[()]
    if raw.ndim == 2 and 1 in raw.shape:
        raw = raw.reshape(-1)
    if raw.ndim == 1 and raw.dtype.kind == "O" and len(raw) and isinstance(raw[0], h5py.Reference):
        return [_matlab_string(ds.file, ref) for ref in raw]
    if raw.ndim == 1 and raw.dtype.kind in "SU":
        return [x.decode() if isinstance(x, bytes) else str(x) for x in raw]
    if raw.ndim == 1 and raw.dtype.kind in "iuf":
        return [str(int(v)) for v in raw]
    raise ValueError(f"unrecognised PulseDB Subject layout <{raw.dtype}, {raw.shape}> "
                     "- verify per plan Task 5 Step 1")


def _is_transposed(shape: tuple[int, ...]) -> bool:
    if len(shape) == 3 and shape[1] == N_CHANNELS and shape[2] == SEG_LEN:
        return False
    if len(shape) == 3 and shape[0] == SEG_LEN and shape[1] == N_CHANNELS:
        return True
    raise ValueError(f"unexpected PulseDB Signals shape {shape}; expected [N,3,{SEG_LEN}]")


def _n_segments(shape: tuple[int, ...]) -> int:
    return shape[2] if _is_transposed(shape) else shape[0]


def _open_group(f: h5py.File, path: Path) -> h5py.Group:
    if GROUP not in f:
        raise KeyError(f"{path}: no top-level group '{GROUP}' (found {list(f.keys())}) "
                       "- verify per plan Task 5 Step 1")
    return f[GROUP]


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
            g = _open_group(f, path)
            ids = _decode_subjects(g[SUBJECT_KEY])
            ages = np.asarray(g[AGE_KEY][()], dtype=np.float64).reshape(-1)
            n_sig = _n_segments(g[SIGNALS_KEY].shape)
            if not len(ids) == len(ages) == n_sig:
                raise ValueError(f"{path}: length mismatch: {len(ids)} subject ids, "
                                 f"{len(ages)} ages, {n_sig} signal segments")
            for i, sid in enumerate(ids):
                if sid not in segments:
                    subject_age[sid] = float(ages[i])  # first segment decides the age group
                    segments[sid] = []
                if len(segments[sid]) < max_segments_per_subject:
                    segments[sid].append((path, i))

    # Pass 2: read only the selected segments, one batched sorted-index read per file.
    chosen = _select_subjects(subject_age, max_subjects, seed)
    wanted: dict[Path, list[tuple[str, int]]] = {}
    for sid in chosen:
        for path, i in segments[sid]:
            wanted.setdefault(path, []).append((sid, i))
    records = []
    for path in wanted:
        with h5py.File(path, "r") as f:
            g = _open_group(f, path)
            sigs = g[SIGNALS_KEY]
            transposed = _is_transposed(sigs.shape)
            ages = np.asarray(g[AGE_KEY][()], dtype=np.float64).reshape(-1)
            idx = sorted({i for _, i in wanted[path]})  # h5py needs increasing indices
            block = sigs[:, :, idx] if transposed else sigs[idx]
            row = {i: j for j, i in enumerate(idx)}
            for sid, i in wanted[path]:
                seg = block[:, :, row[i]].T if transposed else block[row[i]]
                records.append(Record(
                    subject_id=f"pulsedb_{sid}", dataset="pulsedb", domain="hospital",
                    ppg=np.asarray(seg[PPG_CH], dtype=np.float64), fs_ppg=FS,
                    ecg=np.asarray(seg[ECG_CH], dtype=np.float64), fs_ecg=FS,
                    age=float(ages[i]),
                ))
    return records
