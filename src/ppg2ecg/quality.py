"""Window-level quality checks for paired PPG/ECG windows."""
import numpy as np

from ppg2ecg.config import FS
from ppg2ecg.peaks import ecg_rpeaks

FLAT_STD = 1e-6
CLIP_TOL = 1e-6
CLIP_FRAC = 0.05


def rail_mask(x: np.ndarray, tol: float = CLIP_TOL) -> np.ndarray:
    """Samples within `tol` of x's finite max or min (NaN samples are never at the rail)."""
    x = np.asarray(x, dtype=float)
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros(len(x), dtype=bool)
    hi, lo = x[finite].max(), x[finite].min()
    with np.errstate(invalid="ignore"):
        return finite & ((np.abs(x - hi) < tol) | (np.abs(x - lo) < tol))


def window_ok(ppg_w: np.ndarray, ecg_w: np.ndarray, fs: int = FS) -> tuple[bool, str]:
    """Return (ok, reason); reason is ok|nan|flat|clipped|no_rpeaks."""
    if not (np.isfinite(ppg_w).all() and np.isfinite(ecg_w).all()):
        return False, "nan"
    if ppg_w.std() < FLAT_STD or ecg_w.std() < FLAT_STD:
        return False, "flat"
    if rail_mask(ppg_w).mean() > CLIP_FRAC:
        return False, "clipped"
    if len(ecg_rpeaks(ecg_w, fs)) < 2:
        return False, "no_rpeaks"
    return True, "ok"
