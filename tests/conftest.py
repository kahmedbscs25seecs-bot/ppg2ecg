import numpy as np


def make_paired_signal(hr_bpm: float, lag_s: float, fs: int, duration_s: float):
    """Synthetic (ppg, ecg, r_peak_idx).

    ECG: sharp R-peak spike train plus a small T-wave bump after each R.
    PPG: Gaussian pulse at each R-peak + lag_s.
    """
    n = int(round(duration_s * fs))
    period = 60.0 / hr_bpm
    r_times = np.arange(0.5, duration_s - 0.5, period)
    r_idx = np.round(r_times * fs).astype(int)
    t = np.arange(n) / fs
    ecg = np.zeros(n)
    ppg = np.zeros(n)
    for r in r_times:
        ecg += np.exp(-0.5 * ((t - r) / 0.01) ** 2)
        ecg += 0.2 * np.exp(-0.5 * ((t - (r + 0.25)) / 0.04) ** 2)
        ppg += np.exp(-0.5 * ((t - (r + lag_s)) / 0.08) ** 2)
    # small seeded noise on PPG only: no exact flat baseline (as in real sensors)
    ppg += np.random.default_rng(0).normal(0.0, 0.01 * ppg.max(), n)
    return ppg, ecg, r_idx
