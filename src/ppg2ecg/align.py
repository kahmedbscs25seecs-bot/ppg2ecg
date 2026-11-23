"""PPG-to-ECG lag estimation (pulse arrival delay) and alignment."""
import numpy as np

from ppg2ecg.config import FS
from ppg2ecg.peaks import ecg_rpeaks, ppg_peaks

LAG_MIN = 0.05
LAG_MAX = 0.6
LAG_DEFAULT = 0.25
LAG_MIN_BEATS = 5
SNAP_S = 0.06  # detectors can be a few samples off the true maximum; snap to it


def _snap_to_max(x: np.ndarray, idx: np.ndarray, fs: int) -> np.ndarray:
    """Move each peak index to the local maximum of x within +/- SNAP_S.

    Pass an already polarity-neutral signal if peaks may be negative.
    """
    w = int(round(SNAP_S * fs))
    out = np.empty(len(idx), dtype=int)
    for j, i in enumerate(idx):
        lo = max(int(i) - w, 0)
        out[j] = lo + int(np.argmax(x[lo : int(i) + w + 1]))
    return out


def estimate_lag(ppg: np.ndarray, ecg: np.ndarray, fs: int = FS) -> float:
    """Median delay (s) from each R-peak to the first PPG peak in [LAG_MIN, LAG_MAX].

    Falls back to LAG_DEFAULT when fewer than LAG_MIN_BEATS beats are matched.
    """
    r_peaks = _snap_to_max(np.abs(ecg - np.median(ecg)), ecg_rpeaks(ecg, fs), fs)
    p_peaks = np.sort(_snap_to_max(ppg, ppg_peaks(ppg, fs), fs))
    delays = []
    for r in r_peaks:
        lo = r + LAG_MIN * fs
        hi = r + LAG_MAX * fs
        i = np.searchsorted(p_peaks, lo, side="left")
        if i < len(p_peaks) and p_peaks[i] <= hi:
            delays.append((p_peaks[i] - r) / fs)
    if len(delays) < LAG_MIN_BEATS:
        return LAG_DEFAULT
    return float(np.clip(np.median(delays), LAG_MIN, LAG_MAX))


def apply_lag(
    ppg: np.ndarray, ecg: np.ndarray, lag_s: float, fs: int = FS
) -> tuple[np.ndarray, np.ndarray]:
    """Shift PPG earlier by lag_s and trim both signals to equal length.

    Returns two empty arrays when the lag exceeds the record length.
    """
    k = int(round(lag_s * fs))
    if k < 0:
        raise ValueError(f"lag_s must be non-negative, got {lag_s}")
    ppg = np.asarray(ppg)[k:]
    ecg = np.asarray(ecg)
    n = min(len(ppg), len(ecg))
    return ppg[:n], ecg[:n]
