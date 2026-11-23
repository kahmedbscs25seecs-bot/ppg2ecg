"""Shared constants for the ppg2ecg pipeline."""

FS = 128  # common sampling rate (Hz)
WIN = 512  # window length in samples (4 s at 128 Hz)
TRAIN_OVERLAP = 0.1
EVAL_OVERLAP = 0.0
ECG_BAND = (3.0, 45.0)  # Hz
PPG_BAND = (1.0, 8.0)  # Hz
