"""Signal preprocessing: resampling, filtering, normalisation, windowing."""
from fractions import Fraction

import numpy as np
from scipy import signal as sps

from .config import ECG_BAND, FS, PPG_BAND, WIN


def resample(x: np.ndarray, fs_in: float, fs_out: float = FS) -> np.ndarray:
    """Polyphase resample from fs_in to fs_out."""
    ratio = Fraction(fs_out / fs_in).limit_denominator(1000)
    return sps.resample_poly(x, ratio.numerator, ratio.denominator)


def bandpass_ecg(x: np.ndarray, fs: float = FS) -> np.ndarray:
    """Zero-phase FIR band-pass (3-45 Hz, 257 taps)."""
    taps = sps.firwin(257, list(ECG_BAND), pass_zero=False, fs=fs)
    return sps.filtfilt(taps, [1.0], x)


def bandpass_ppg(x: np.ndarray, fs: float = FS) -> np.ndarray:
    """Zero-phase 4th-order Butterworth band-pass (1-8 Hz)."""
    sos = sps.butter(4, PPG_BAND, btype="bandpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x)


def zscore(x: np.ndarray) -> np.ndarray:
    """Standardise, ignoring NaNs; NaNs are preserved in the output."""
    x = np.asarray(x, dtype=float)
    std = np.nanstd(x)
    return (x - np.nanmean(x)) / (std if std > 0 else 1.0)


def segment(x: np.ndarray, win: int = WIN, overlap: float = 0.0):
    """Cut x into windows. Returns (windows [N, win], start indices [N])."""
    stride = max(1, round(win * (1 - overlap)))
    starts = np.arange(0, len(x) - win + 1, stride)
    if len(starts) == 0:
        return np.empty((0, win), dtype=x.dtype), starts
    return np.stack([x[s:s + win] for s in starts]), starts


def minmax_window(w: np.ndarray) -> np.ndarray:
    """Scale a window to [-1, 1]; a constant window maps to zeros."""
    lo, hi = w.min(), w.max()
    if hi == lo:
        return np.zeros_like(w, dtype=float)
    return 2.0 * (w - lo) / (hi - lo) - 1.0
