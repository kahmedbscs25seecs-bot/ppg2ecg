import numpy as np
import pytest
from conftest import make_paired_signal

from ppg2ecg.config import FS
from ppg2ecg.metrics import frechet, hr_mae, hr_series, impute_carry_forward, prd, rmse


def test_rmse_prd_zero_for_identical():
    x = np.sin(np.linspace(0, 6, 100))
    assert rmse(x, x) == 0 and prd(x, x) == 0


def test_rmse_prd_known_values():
    a = np.array([1.0, 1.0, 1.0, 1.0])
    b = np.array([2.0, 2.0, 2.0, 2.0])
    assert rmse(a, b) == pytest.approx(1.0)
    assert prd(a, b) == pytest.approx(100.0 * np.sqrt(4 / 4))


def test_frechet_known_value():
    assert frechet(np.zeros(5), np.ones(5)) == pytest.approx(1.0)


def test_frechet_identity_and_symmetry():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=40), rng.normal(size=40)
    assert frechet(x, x) == 0
    assert frechet(x, y) == pytest.approx(frechet(y, x))
    assert frechet(x, y) > 0


def test_frechet_different_lengths_shared_time_axis():
    # discrete nodes on a shared [0,1] time axis: value gap 1, small time offset
    assert frechet(np.zeros(5), np.ones(9)) == pytest.approx(1.0, abs=0.05)
    assert frechet(np.zeros(5), np.ones(9)) >= 1.0


def test_impute_carry_forward_per_group():
    hr = np.array([np.nan, 80.0, np.nan, np.nan, 60.0, np.nan])
    g = np.array(["a", "a", "a", "b", "b", "b"])
    out = impute_carry_forward(hr, g)
    np.testing.assert_allclose(out, [75.0, 80.0, 80.0, 75.0, 60.0, 60.0])
    assert np.isnan(hr[0])  # input untouched


def test_hr_mae_counts_failures_with_carry_forward():
    est = np.array([70, np.nan, 80.0])
    ref = np.array([70, 72, 80.0])
    g = np.array(["s1"] * 3)
    r = hr_mae(est, ref, g)
    assert r["failure_rate"] == pytest.approx(1 / 3) and r["mae"] == pytest.approx(2 / 3)
    assert r["n"] == 3


def test_hr_mae_excludes_reference_failures():
    r = hr_mae(np.array([70, 75.0]), np.array([70, np.nan]), np.array(["s1"] * 2))
    assert r["n"] == 1


def test_hr_mae_imputes_before_excluding_reference_failures():
    # window 1: reference fails, estimate 90 is still the carry-forward source for window 2
    est = np.array([90.0, 90.0, np.nan])
    ref = np.array([np.nan, 60.0, 60.0])
    r = hr_mae(est, ref, np.array(["s"] * 3))
    assert r["n"] == 2
    assert r["failure_rate"] == pytest.approx(0.5)
    assert r["mae"] == pytest.approx(30.0)
    # carry-forward must not leak across groups
    est2 = np.array([90.0, np.nan])
    r2 = hr_mae(est2, np.array([90.0, 75.0]), np.array(["a", "b"]))
    assert r2["mae"] == pytest.approx(0.0)  # b uses fallback 75


def test_hr_mae_all_reference_failed(recwarn):
    r = hr_mae(np.array([70.0, 71.0]), np.full(2, np.nan), np.array(["s"] * 2))
    assert r["n"] == 0 and np.isnan(r["mae"]) and np.isnan(r["failure_rate"])
    assert len(recwarn) == 0


def test_hr_series_ecg_and_ppg():
    ppg, ecg, _ = make_paired_signal(hr_bpm=72, lag_s=0.0, fs=FS, duration_s=16)
    hr_e = hr_series([ecg, ecg[: FS * 8]], "ecg")
    hr_p = hr_series([ppg], "ppg")
    assert hr_e.shape == (2,) and hr_p.shape == (1,)
    assert np.all(np.abs(hr_e - 72) < 3)
    assert abs(hr_p[0] - 72) < 3


def test_hr_series_nan_on_failure_and_bad_kind():
    out = hr_series([np.zeros(FS * 4)], "ecg")
    assert np.isnan(out[0])
    with pytest.raises(ValueError):
        hr_series([np.zeros(10)], "emg")
