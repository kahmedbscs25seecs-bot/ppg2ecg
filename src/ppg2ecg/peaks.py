"""R-peak / systolic-peak detection and heart rate from peak indices."""
import logging
import warnings

import neurokit2 as nk
import numpy as np
from neurokit2.misc import NeuroKitWarning

from ppg2ecg.config import FS

logger = logging.getLogger(__name__)

RR_MIN_S = 0.3
RR_MAX_S = 2.0


def _is_degenerate(exc: Exception) -> bool:
    """True for the errors neurokit2 raises on constant/very short/empty input."""
    if isinstance(exc, (IndexError, ValueError)):
        return True
    return isinstance(exc, TypeError) and str(exc).startswith("NeuroKit error")


def _detect(name: str, fn, signal: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=NeuroKitWarning)
        try:
            return np.asarray(fn(signal), dtype=int)
        except (IndexError, ValueError, TypeError) as exc:
            if not _is_degenerate(exc):
                raise
            logger.warning("%s detection failed on degenerate input: %s", name, exc)
            return np.array([], dtype=int)


def ecg_rpeaks(ecg: np.ndarray, fs: int = FS) -> np.ndarray:
    """Sample indices of ECG R-peaks (Hamilton 2002)."""
    return _detect(
        "ECG R-peak",
        lambda x: nk.ecg_peaks(x, sampling_rate=fs, method="hamilton2002")[1]["ECG_R_Peaks"],
        ecg,
    )


def ppg_peaks(ppg: np.ndarray, fs: int = FS) -> np.ndarray:
    """Sample indices of PPG systolic peaks (Elgendi)."""
    return _detect(
        "PPG peak",
        lambda x: nk.ppg_findpeaks(x, sampling_rate=fs, method="elgendi")["PPG_Peaks"],
        ppg,
    )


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
