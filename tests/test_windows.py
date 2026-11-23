import time

import numpy as np
from conftest import make_paired_signal

from ppg2ecg.config import FS, WIN
from ppg2ecg.records import Record
from ppg2ecg.windows import (
    WindowSet, _prepare, _record_meta, _subject_stats, _window_meta, build_windows,
)


def _record(subject="x_1", dataset="x", domain="wrist", seed_hr=70, dur=60, fs_ppg=64,
            fs_ecg=700, lag=0.25, **kw):
    ppg, _, _ = make_paired_signal(seed_hr, lag, fs_ppg, dur)
    _, ecg, _ = make_paired_signal(seed_hr, lag, fs_ecg, dur)
    return Record(subject, dataset, domain, ppg, fs_ppg, ecg, fs_ecg, 30.0, **kw)


def test_build_windows_keeps_ppg_ecg_time_aligned():
    ws, rep = build_windows([_record()], overlap=0.0)
    assert len(ws.ppg) > 5
    assert ws.ppg.shape[1] == WIN and ws.ppg.dtype == np.float32
    assert ws.ppg.min() >= -1 and ws.ppg.max() <= 1
    # Ground truth: R-peaks at 0.5 + k*period s in the (unshifted) ECG; after alignment the
    # PPG pulse must sit on the same sample. Detectors are a few samples biased, so compare
    # against the true maxima near each known R position.
    r_times = np.arange(0.5, 59.5, 60.0 / 70)
    checked = 0
    for p, e, s0 in zip(ws.ppg, ws.ecg, ws.start_s):
        for r in np.round(r_times * FS).astype(int) - int(round(s0 * FS)):
            if 8 <= r < WIN - 8:
                assert abs(int(np.argmax(e[r - 8:r + 9])) - 8) <= 3
                assert abs(int(np.argmax(p[r - 8:r + 9])) - 8) <= 3
                checked += 1
    assert checked > 20
    assert rep["x"]["ok"] == len(ws.ppg)


def test_build_windows_drops_nan_windows():
    rec = _record()
    rec.ecg[20 * 700:22 * 700] = np.nan
    ws, rep = build_windows([rec], overlap=0.0)
    assert rep["x"]["nan"] >= 1
    # no kept window overlaps the NaN span (20-22 s of aligned record)
    assert np.all((ws.start_s + WIN / FS <= 20.0) | (ws.start_s >= 22.0))
    assert np.isfinite(ws.ppg).all() and np.isfinite(ws.ecg).all()


def test_short_records_are_counted():
    rec = _record(dur=5)
    ws, rep = build_windows([rec], overlap=0.0)
    assert len(ws.ppg) == 0 and ws.ppg.shape == (0, WIN)
    assert rep["x"]["too_short"] == 1


def test_metadata_motion_activity_and_record_idx():
    n = 60 * 32
    acc = np.zeros((n, 3))
    acc[:, 0] = np.where(np.arange(n) < n // 2, 1.0, 0.0)
    acc[n // 2:, 0] = np.tile([0.0, 2.0], (n - n // 2) // 2 + 1)[: n - n // 2]
    act = np.array(["sit"] * 30 + ["walk"] * 30)
    r1 = _record("x_1", acc=acc, fs_acc=32.0, activity=act, fs_activity=1.0)
    r2 = _record("x_2", seed_hr=80)
    ws, _ = build_windows([r1, r2], overlap=0.0)
    first = ws.record_idx == 0
    assert set(ws.record_idx) == {0, 1}
    assert np.all(ws.subject[first] == "x_1") and np.all(ws.subject[~first] == "x_2")
    assert np.all(ws.age == 30.0)
    assert np.all(ws.dataset == "x") and np.all(ws.domain == "wrist")
    assert np.isfinite(ws.motion[first]).all() and np.isnan(ws.motion[~first]).all()
    assert np.all(ws.activity[~first] == "unknown")
    early = first & (ws.start_s < 20)
    late = first & (ws.start_s > 36)
    assert np.all(ws.activity[early] == "sit") and np.all(ws.activity[late] == "walk")
    assert ws.motion[late].min() > 0.5 and ws.motion[early].max() < 0.01


def test_overlap_increases_window_count():
    recs = [_record("x_1", dur=30), _record("x_1", dur=30)]
    ws0, _ = build_windows(recs, overlap=0.0)
    ws1, _ = build_windows(recs, overlap=0.5)
    assert len(ws1.ppg) > len(ws0.ppg)


def test_subject_stats_are_pooled_across_records():
    r1 = _record("x_1", dur=30)
    r2 = _record("x_1", dur=30, seed_hr=90)
    r2.ppg = r2.ppg * 5 + 3
    r2.ecg = r2.ecg * 4
    prs = [_prepare(r, i)[0] for i, r in enumerate((r1, r2))]
    pm, ps, em, es = _subject_stats(prs)
    pv = np.concatenate([q.ppg for q in prs])
    ev = np.concatenate([q.ecg for q in prs])
    np.testing.assert_allclose([pm, ps, em, es], [pv.mean(), pv.std(), ev.mean(), ev.std()])
    sep = [_subject_stats([q]) for q in prs]
    assert not np.isclose(sep[0][1], ps) and not np.isclose(sep[1][1], ps)


def test_ppg_nan_run_is_dropped_after_lag_shift():
    rec = _record()
    rec.ppg[30 * 64:32 * 64] = np.nan  # original time 30-32 s
    ws, rep = build_windows([rec], overlap=0.0)
    assert rep["x"]["nan"] >= 1
    # aligned PPG is shifted earlier by 0.25 s: NaN spans aligned time 29.75-31.75 s
    assert np.all((ws.start_s + WIN / FS <= 29.75) | (ws.start_s >= 31.75))
    assert np.isfinite(ws.ppg).all()


def test_all_nan_record_reason():
    rec = _record()
    rec.ecg[:] = np.nan
    ws, rep = build_windows([rec], overlap=0.0)
    assert rep["x"]["all_nan"] == 1 and "too_short" not in rep["x"] and len(ws.ppg) == 0


def test_concat_rebases_record_idx():
    a, _ = build_windows([_record("x_1", dur=30), _record("x_2", dur=30)], overlap=0.0)
    b, _ = build_windows([_record("y_1", dur=30)], overlap=0.0)
    assert a.record_idx.min() == 0 and b.record_idx.min() == 0
    c = WindowSet.concat([a, b])
    assert sorted(set(c.record_idx)) == [0, 1, 2]
    np.testing.assert_array_equal(c.record_idx[: len(a.ppg)], a.record_idx)
    assert np.all(c.subject[c.record_idx == 2] == "y_1")
    assert np.all(np.diff(c.start_s[c.record_idx == 2]) > 0)  # in-record order kept


def test_windowset_roundtrip(tmp_path):
    ws, _ = build_windows([_record(dur=30)], overlap=0.0)
    p = tmp_path / "w.npz"
    ws.save(p)
    back = WindowSet.load(p)
    for f in ("ppg", "ecg", "subject", "dataset", "domain", "start_s", "record_idx",
              "age", "motion", "activity"):
        np.testing.assert_array_equal(getattr(ws, f), getattr(back, f))
    sub = back.select(back.start_s < 10)
    assert len(sub.ppg) == int((back.start_s < 10).sum())


def test_window_meta_is_fast_on_long_activity_arrays():
    # WESAD: a 700 Hz label per sample, ~5M per subject. Encoding once per record plus
    # 50 window lookups must stay cheap (it used to cost ~0.7 s per window).
    labels = np.array(["wesad_baseline", "wesad_stress", "unknown"], dtype=object)
    act = labels[np.arange(5_000_000) // 1_000_000 % 3]
    rec = _record(dur=5, activity=act, fs_activity=700.0)
    t0 = time.perf_counter()
    meta = _record_meta(rec)
    got = [_window_meta(meta, 0, int(s * FS))[1] for s in np.arange(50) * 100.0]
    assert time.perf_counter() - t0 < 2.0
    # 1M labels = 1428.6 s per block: baseline, stress, unknown, baseline, stress
    expect = [labels[int(s * 700) // 1_000_000 % 3] for s in np.arange(50) * 100.0 + 2.0]
    assert got == expect


def test_window_meta_activity_ties_go_to_first_sorted_label():
    act = np.array(["walk", "sit"] * 2)  # 4 s at 1 Hz: one window, 2 vs 2
    rec = _record(dur=5, activity=act, fs_activity=1.0)
    assert _window_meta(_record_meta(rec), 0, 0)[1] == "sit"


def test_clipped_raw_ppg_windows_are_dropped():
    # Pulse tops in 20-30 s (original time) saturate at the record's raw max. Filtering
    # removes the plateau, so only the raw-signal rail mask can catch it.
    rec = _record()
    seg = slice(20 * 64, 30 * 64)
    rec.ppg[seg] = np.minimum(rec.ppg[seg] * 3, rec.ppg.max())
    ws, rep = build_windows([rec], overlap=0.0)
    clean, rep_clean = build_windows([_record()], overlap=0.0)
    assert "clipped" not in rep_clean["x"]
    assert rep["x"]["clipped"] >= 2
    inside = (ws.start_s >= 19.75) & (ws.start_s + WIN / FS <= 29.75)  # lag-shifted span
    assert not inside.any()
    assert len(ws.ppg) == len(clean.ppg) - rep["x"]["clipped"]
