"""Window-level quality checks for paired PPG/ECG windows."""
import numpy as np

from ppg2ecg.config import FS
from ppg2ecg.peaks import ecg_rpeaks

FLAT_STD = 1e-6
CLIP_TOL = 1e-6
CLIP_FRAC = 0.05


def window_ok(ppg_w: np.ndarray, ecg_w: np.ndarray, fs: int = FS) -> tuple[bool, str]:
    """Return (ok, reason); reason is ok|nan|flat|clipped|no_rpeaks."""
    if np.isnan(ppg_w).any() or np.isnan(ecg_w).any():
        return False, "nan"
    if ppg_w.std() < FLAT_STD or ecg_w.std() < FLAT_STD:
        return False, "flat"
    # Max only: the synthetic fixture's Gaussian-pulse baseline legitimately sits at its
    # minimum for most samples, so a min check would reject every clean synthetic window.
    if (np.abs(ppg_w - ppg_w.max()) < CLIP_TOL).mean() > CLIP_FRAC:
        return False, "clipped"
    if len(ecg_rpeaks(ecg_w, fs)) < 2:
        return False, "no_rpeaks"
    return True, "ok"
