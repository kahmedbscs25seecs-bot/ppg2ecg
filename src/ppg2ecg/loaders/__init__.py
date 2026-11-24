"""Dataset loaders. Each returns a list of `ppg2ecg.records.Record`."""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np

FS_BVP = 64.0
FS_ACC = 32.0
FS_ECG = 700.0


def subject_pickles(root: Path | str) -> list[tuple[int, Path]]:
    """Find S{i}/S{i}.pkl under root, sorted numerically (S2 before S10).

    Raises FileNotFoundError when there are none (e.g. a wrongly nested unzip)."""
    found = []
    for p in Path(root).glob("S*/S*.pkl"):
        m = re.fullmatch(r"S(\d+)", p.stem)
        if m:
            found.append((int(m.group(1)), p))
    if not found:
        raise FileNotFoundError(f"no subject pickles (S*/S*.pkl) found under {root}")
    return sorted(found)


def read_pickle(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def flat(x) -> np.ndarray:
    """(n,1) or (n,) array -> 1-D float64."""
    return np.asarray(x, dtype=np.float64).reshape(-1)


def map_codes(codes, labels: dict[int, str]) -> np.ndarray:
    """Map integer codes to string labels; anything unmapped -> "unknown"."""
    ints = np.asarray(codes).reshape(-1).astype(int)
    return np.array([labels.get(int(c), "unknown") for c in ints], dtype=object)
