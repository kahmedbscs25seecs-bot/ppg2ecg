import numpy as np

from ppg2ecg.config import FS
from ppg2ecg.signals import (
    bandpass_ecg,
    bandpass_ppg,
    minmax_window,
    resample,
    segment,
    zscore,
)
from conftest import make_paired_signal


def _sine(f, n=FS * 20):
    return np.sin(2 * np.pi * f * np.arange(n) / FS)


def _kept(y, x):
    m = slice(FS * 2, -FS * 2)  # ignore edge transients
    return np.sum(y[m] ** 2) / np.sum(x[m] ** 2)


def test_resample_length():
    assert resample(np.zeros(7000), 700).shape == (1280,)


def test_bandpass_ecg_removes_wander_and_mains():
    for f in (0.2, 60.0):
        assert _kept(bandpass_ecg(_sine(f)), _sine(f)) < 0.05
    assert _kept(bandpass_ecg(_sine(10.0)), _sine(10.0)) > 0.8


def test_bandpass_ppg_keeps_pulse_removes_hf():
    assert _kept(bandpass_ppg(_sine(1.5)), _sine(1.5)) > 0.8
    assert _kept(bandpass_ppg(_sine(20.0)), _sine(20.0)) < 0.05


def test_segment_counts_and_starts():
    w, s = segment(np.arange(5120.), overlap=0.1)
    assert w.shape == (10, 512) and s[1] == 461
    w0, s0 = segment(np.arange(5120.), overlap=0.0)
    assert w0.shape == (10, 512) and s0[1] == 512


def test_minmax_window_range_and_constant():
    w = minmax_window(np.random.randn(512))
    assert w.min() == -1 and w.max() == 1
    assert np.all(minmax_window(np.ones(512)) == 0)


def test_zscore_ignores_nan():
    z = zscore(np.array([1., 2., np.nan, 3.]))
    assert np.isnan(z[2]) and abs(np.nanmean(z)) < 1e-9


def test_make_paired_signal_lag():
    ppg, ecg, r = make_paired_signal(60, 0.2, FS, 10)
    assert len(ppg) == len(ecg) == 10 * FS
    assert np.all(ecg[r] > 0.9)
    assert abs(int(np.argmax(ppg[: r[1] - 10])) - (r[0] + round(0.2 * FS))) <= 1
