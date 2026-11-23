"""Window-level quality checks for paired PPG/ECG windows."""
import numpy as np

from ppg2ecg.config import FS
from ppg2ecg.peaks import ecg_rpeaks

FLAT_STD = 1e-6
CLIP_TOL = 1e-6
CLIP_FRAC = 0.05


def window_ok(ppg_w: np.ndarray, ecg_w: np.ndarray, fs: int = FS) -> tuple[bool, str]:
    """Return (ok, reason); reason is ok|nan|flat|clipped|no_rpeaks."""
    if not (np.isfinite(ppg_w).all() and np.isfinite(ecg_w).all()):
        return False, "nan"
    if ppg_w.std() < FLAT_STD or ecg_w.std() < FLAT_STD:
        return False, "flat"
    at_rail = (np.abs(ppg_w - ppg_w.max()) < CLIP_TOL) | (np.abs(ppg_w - ppg_w.min()) < CLIP_TOL)
    if at_rail.mean() > CLIP_FRAC:
        return False, "clipped"
    if len(ecg_rpeaks(ecg_w, fs)) < 2:
        return False, "no_rpeaks"
    return True, "ok"
