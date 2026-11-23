import numpy as np
from conftest import make_paired_signal

import pytest

import ppg2ecg.peaks as peaks_mod
from ppg2ecg.peaks import ecg_rpeaks, hr_from_peaks, ppg_peaks
from ppg2ecg.quality import window_ok


def test_hr_from_synthetic_ecg_and_ppg():
    ppg, ecg, _ = make_paired_signal(72, 0.25, 128, 16)
    assert abs(hr_from_peaks(ecg_rpeaks(ecg)) - 72) < 3
    assert abs(hr_from_peaks(ppg_peaks(ppg)) - 72) < 3


def test_hr_nan_with_fewer_than_two_peaks():
    assert np.isnan(hr_from_peaks(np.array([100])))


def test_hr_ignores_implausible_intervals():
    # one 0.1 s interval (dropped) among 1 s intervals
    peaks = np.array([0, 128, 256, 269, 397])
    assert abs(hr_from_peaks(peaks, fs=128) - 60) < 1e-6


def test_window_ok_rejects_nan_and_flat():
    ppg, ecg, _ = make_paired_signal(70, 0.25, 128, 4)
    assert window_ok(ppg, ecg) == (True, "ok")
    bad = ecg.copy()
    bad[10] = np.nan
    assert window_ok(ppg, bad)[1] == "nan"
    assert window_ok(np.zeros(512), ecg)[1] == "flat"


def test_window_ok_rejects_clipped():
    ppg, ecg, _ = make_paired_signal(70, 0.25, 128, 4)
    clipped = np.minimum(ppg, 0.5 * ppg.max())
    assert (clipped == clipped.max()).mean() > 0.05
    assert window_ok(clipped, ecg)[1] == "clipped"


def test_window_ok_rejects_clipped_at_min():
    ppg, ecg, _ = make_paired_signal(70, 0.25, 128, 4)
    clipped = np.maximum(ppg, np.percentile(ppg, 20))
    assert window_ok(clipped, ecg)[1] == "clipped"


def test_window_ok_rejects_no_rpeaks():
    ppg, _, _ = make_paired_signal(70, 0.25, 128, 4)
    ecg = np.sin(2 * np.pi * 0.05 * np.arange(512) / 128)  # slow drift, no beats
    assert window_ok(ppg, ecg) == (False, "no_rpeaks")


def test_window_ok_rejects_inf_as_nan():
    ppg, ecg, _ = make_paired_signal(70, 0.25, 128, 4)
    bad = ecg.copy()
    bad[5] = np.inf
    assert window_ok(ppg, bad) == (False, "nan")


def test_window_ok_rejects_flat_ecg():
    ppg, _, _ = make_paired_signal(70, 0.25, 128, 4)
    assert window_ok(ppg, np.full(512, 0.3)) == (False, "flat")


@pytest.mark.parametrize("sig", [np.ones(512), np.ones(5), np.array([])])
def test_degenerate_input_returns_empty(sig, caplog):
    with caplog.at_level("DEBUG", logger="ppg2ecg.peaks"):
        assert ecg_rpeaks(sig).size == 0
        assert ppg_peaks(sig).size == 0


def test_degenerate_input_is_logged_at_debug_only(caplog):
    with caplog.at_level("DEBUG", logger="ppg2ecg.peaks"):
        ppg_peaks(np.ones(512))
    assert "degenerate" in caplog.text
    assert {r.levelname for r in caplog.records} == {"DEBUG"}


def test_unexpected_errors_propagate(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("api changed")

    monkeypatch.setattr(peaks_mod.nk, "ppg_findpeaks", boom)
    monkeypatch.setattr(peaks_mod.nk, "ecg_peaks", boom)
    with pytest.raises(RuntimeError):
        ppg_peaks(np.ones(512))
    with pytest.raises(RuntimeError):
        ecg_rpeaks(np.ones(512))


def test_unexpected_typeerror_propagates(monkeypatch):
    def boom(*a, **k):
        raise TypeError("bad dtype")

    monkeypatch.setattr(peaks_mod.nk, "ppg_findpeaks", boom)
    with pytest.raises(TypeError):
        ppg_peaks(np.ones(512))
