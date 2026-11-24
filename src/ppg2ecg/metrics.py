"""Waveform metrics (RMSE, PRD, Frechet) and fair heart-rate comparison metrics."""
from typing import Literal

import numpy as np
from numba import njit

from ppg2ecg.config import FS
from ppg2ecg.peaks import ecg_rpeaks, hr_from_peaks, ppg_peaks


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def prd(a: np.ndarray, b: np.ndarray) -> float:
    """Percent root-mean-square difference; `a` is the real (reference) signal."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(100.0 * np.sqrt(np.sum((a - b) ** 2) / np.sum(a**2)))


@njit(cache=True)
def _frechet(a, b):
    n, m = a.shape[0], b.shape[0]
    ta = np.zeros(n)
    tb = np.zeros(m)
    for i in range(1, n):
        ta[i] = i / (n - 1)
    for j in range(1, m):
        tb[j] = j / (m - 1)
    ca = np.empty((n, m))
    for i in range(n):
        for j in range(m):
            d = np.sqrt((ta[i] - tb[j]) ** 2 + (a[i] - b[j]) ** 2)
            if i == 0 and j == 0:
                ca[i, j] = d
            elif i == 0:
                ca[i, j] = max(ca[i, j - 1], d)
            elif j == 0:
                ca[i, j] = max(ca[i - 1, j], d)
            else:
                best = min(ca[i - 1, j], ca[i, j - 1], ca[i - 1, j - 1])
                ca[i, j] = max(best, d)
    return ca[n - 1, m - 1]


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    """Discrete Frechet distance between two 1-D signals as curves (t, value).

    t is sample index / (len - 1), so both curves share the time axis [0, 1].
    O(len(a) * len(b)) dynamic program.
    """
    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    return float(_frechet(a, b))


def hr_series(signals: list[np.ndarray], kind: Literal["ecg", "ppg"], fs: int = FS) -> np.ndarray:
    """One heart rate (bpm) per signal segment; NaN where estimation fails."""
    if kind == "ecg":
        detect = ecg_rpeaks
    elif kind == "ppg":
        detect = ppg_peaks
    else:
        raise ValueError(f"kind must be 'ecg' or 'ppg', got {kind!r}")
    return np.array([hr_from_peaks(detect(s, fs), fs) for s in signals], dtype=float)


def impute_carry_forward(hr: np.ndarray, groups: np.ndarray, first_fallback: float = 75.0) -> np.ndarray:
    """Replace NaN with the previous valid value of the same group.

    Assumes `hr` is in time order within each group. A group's leading NaNs
    (no earlier valid value) take `first_fallback`. Returns a new array.
    """
    out = np.array(hr, dtype=float)
    last: dict = {}
    for i, g in enumerate(groups):
        if np.isnan(out[i]):
            out[i] = last.get(g, first_fallback)
        else:
            last[g] = out[i]
    return out


def hr_mae(hr_est: np.ndarray, hr_ref: np.ndarray, groups: np.ndarray) -> dict:
    """HR mean absolute error with fair handling of failures.

    Inputs must already be in time order within each group (callers guarantee it).
    1. Failed estimates are imputed by carry-forward within each group (on the
       full sequence, so values propagate across reference-failed windows).
    2. Windows whose reference HR is NaN are then excluded.
    3. MAE is taken over the remaining windows.

    Returns {"mae", "failure_rate", "n"}; failure_rate is the fraction of the
    remaining windows whose ORIGINAL estimate was NaN. If no reference is valid,
    mae and failure_rate are NaN and n is 0.
    """
    hr_est = np.asarray(hr_est, dtype=float)
    hr_ref = np.asarray(hr_ref, dtype=float)
    groups = np.asarray(groups)
    imputed = impute_carry_forward(hr_est, groups)
    keep = ~np.isnan(hr_ref)
    n = int(keep.sum())
    if n == 0:
        return {"mae": float("nan"), "failure_rate": float("nan"), "n": 0}
    return {
        "mae": float(np.mean(np.abs(imputed[keep] - hr_ref[keep]))),
        "failure_rate": float(np.mean(np.isnan(hr_est[keep]))),
        "n": n,
    }
