"""R-peak / systolic-peak detection and heart rate from peak indices."""
import warnings

import neurokit2 as nk
import numpy as np

from ppg2ecg.config import FS

RR_MIN_S = 0.3
RR_MAX_S = 2.0


def ecg_rpeaks(ecg: np.ndarray, fs: int = FS) -> np.ndarray:
    """Sample indices of ECG R-peaks (Hamilton 2002)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            _, info = nk.ecg_peaks(ecg, sampling_rate=fs, method="hamilton2002")
        except Exception:
            return np.array([], dtype=int)
    return np.asarray(info["ECG_R_Peaks"], dtype=int)


def ppg_peaks(ppg: np.ndarray, fs: int = FS) -> np.ndarray:
    """Sample indices of PPG systolic peaks (Elgendi)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            peaks = nk.ppg_findpeaks(ppg, sampling_rate=fs, method="elgendi")
        except Exception:
            return np.array([], dtype=int)
    return np.asarray(peaks["PPG_Peaks"], dtype=int)


def hr_from_peaks(peaks: np.ndarray, fs: int = FS) -> float:
    """Heart rate in bpm from 60 / median RR, keeping RR in [0.3, 2.0] s.

    Returns NaN when fewer than 2 valid peaks/intervals exist.
    """
    peaks = np.asarray(peaks)
    if peaks.size < 2:
        return float("nan")
    rr = np.diff(peaks) / fs
    rr = rr[(rr >= RR_MIN_S) & (rr <= RR_MAX_S)]
    if rr.size == 0:
        return float("nan")
    return float(60.0 / np.median(rr))
