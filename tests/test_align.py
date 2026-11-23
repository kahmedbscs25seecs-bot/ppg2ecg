import numpy as np
from conftest import make_paired_signal

from ppg2ecg.align import LAG_DEFAULT, apply_lag, estimate_lag
from ppg2ecg.peaks import ppg_peaks


def test_estimate_lag_recovers_known_delay():
    ppg, ecg, _ = make_paired_signal(70, 0.30, 128, 30)
    assert abs(estimate_lag(ppg, ecg) - 0.30) < 0.03


def test_estimate_lag_falls_back_when_no_beats():
    assert estimate_lag(np.random.randn(1280) * 1e-3, np.zeros(1280)) == LAG_DEFAULT


def test_apply_lag_aligns_and_equalises_length():
    ppg, ecg, r = make_paired_signal(70, 0.30, 128, 30)
    p2, e2 = apply_lag(ppg, ecg, 0.30)
    assert len(p2) == len(e2)
    # use the known R-peaks: the detector itself sits a few samples late on this ECG
    pk = ppg_peaks(p2)
    assert len(pk) > 5
    for rr in r[r < len(p2) - 10]:
        assert np.min(np.abs(pk - rr)) <= 2


def test_apply_lag_zero_keeps_full_signal():
    ppg, ecg, _ = make_paired_signal(70, 0.30, 128, 30)
    p2, e2 = apply_lag(ppg, ecg, 0.0)
    assert len(p2) == len(e2) == len(ppg)
    np.testing.assert_array_equal(p2, ppg)
    np.testing.assert_array_equal(e2, ecg)


def test_apply_lag_unequal_input_lengths_trimmed():
    p2, e2 = apply_lag(np.arange(100.0), np.arange(90.0), 10 / 128)
    assert len(p2) == len(e2) == 90
    assert p2[0] == 10.0 and e2[0] == 0.0
