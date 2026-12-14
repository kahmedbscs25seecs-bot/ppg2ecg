import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import make_paired_signal

from ppg2ecg import plots
from ppg2ecg.config import FS, WIN, ExperimentConfig
from ppg2ecg.evaluate import (
    ensemble_hr,
    choose_motion_threshold,
    evaluate,
    predict,
    stitch_segments,
)
from ppg2ecg.models.generator import AttentionUNet1d
from ppg2ecg.trainer import CycleGANTrainer
from ppg2ecg.windows import WindowSet

_SCRIPT = Path(__file__).parents[1] / "scripts" / "evaluate.py"
_spec = importlib.util.spec_from_file_location("evaluate_script", _SCRIPT)
evaluate_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluate_script)


def _scale(x):
    return (2 * (x - x.min()) / (x.max() - x.min() + 1e-8) - 1).astype(np.float32)


def _record(subject, dataset, rec_idx, n_windows, hr, age=30.0, motion=None, activity=None):
    """n_windows contiguous 4 s windows of one synthetic record."""
    p, e, _ = make_paired_signal(hr, 0.2, FS, n_windows * WIN / FS)
    motion = np.full(n_windows, np.nan) if motion is None else np.asarray(motion, dtype=float)
    activity = np.full(n_windows, "unknown") if activity is None else np.asarray(activity)
    return WindowSet(
        ppg=np.stack([_scale(p[k * WIN:(k + 1) * WIN]) for k in range(n_windows)]),
        ecg=np.stack([_scale(e[k * WIN:(k + 1) * WIN]) for k in range(n_windows)]),
        subject=np.full(n_windows, subject), dataset=np.full(n_windows, dataset),
        domain=np.full(n_windows, "wrist"), start_s=np.arange(n_windows) * 4.0,
        record_idx=np.full(n_windows, rec_idx), age=np.full(n_windows, age, dtype=float),
        motion=motion, activity=activity,
    )


def _wrist_ws():
    """DaLiA-like (activity + motion) and WESAD-like (unknown activity, NaN motion) windows."""
    dalia = [
        _record("dalia_S1", "dalia", 0, 8, 65, age=17.0, motion=[0.1] * 4 + [5.0] * 4,
                activity=["sitting"] * 4 + ["walking"] * 4),
        _record("dalia_S2", "dalia", 1, 8, 80, age=18.0, motion=[0.2] * 8, activity=["sitting"] * 8),
    ]
    wesad = [_record("wesad_S3", "wesad", 2, 8, 72, age=np.nan)]
    return WindowSet.concat(dalia + wesad, rebase=False)


def test_perfect_generator_scores_zero(tmp_path):
    ws = _wrist_ws()
    res = evaluate(ws, gen_ecg=ws.ecg.copy(), low_motion_threshold=1.0)
    assert np.allclose(res.waveform["rmse"], 0.0)
    assert np.allclose(res.waveform["prd"], 0.0)
    gen = res.hr[res.hr["method"] == "gen_ecg"].set_index("window_s")
    for s in (4, 8, 16):
        assert gen.loc[s, "mae"] == pytest.approx(0.0)
        assert gen.loc[s, "n"] > 0
    res.to_dir(tmp_path / "out")
    for name in ("waveform", "hr", "hr_per_subject", "by_activity", "by_age_group", "low_motion"):
        assert (tmp_path / "out" / f"{name}.csv").exists()
    text = (tmp_path / "out" / "summary.json").read_text()
    summary = json.loads(text, parse_constant=lambda c: pytest.fail(f"non-JSON constant {c}"))
    assert set(summary["verdict"]) == {"4", "8", "16"}


def test_stitch_only_contiguous():
    r0 = _record("a", "dalia", 0, 5, 70)
    r0 = r0.select(np.array([0, 1, 3, 4]))  # starts 0, 4, 12, 16: gap at 8
    r1 = _record("b", "dalia", 1, 3, 70)  # starts 0, 4, 8: tail window dropped at 8 s
    ws = WindowSet.concat([r1, r0], rebase=False)
    ws = ws.select(np.array([5, 0, 3, 6, 1, 4, 2]))  # shuffled
    signals = np.repeat(np.arange(len(ws.ppg), dtype=float)[:, None], WIN, axis=1)
    segs, subj, first = stitch_segments(ws, signals, 8)
    assert len(segs) == 3
    assert all(s.shape == (2 * WIN,) for s in segs)
    # time order: (record_idx, start_s)
    assert list(zip(ws.record_idx[first], ws.start_s[first])) == [(0, 0.0), (0, 12.0), (1, 0.0)]
    assert list(subj) == ["a", "a", "b"]
    for seg, f in zip(segs, first):
        a, b = seg[0], seg[WIN]  # window indices that were concatenated
        assert ws.record_idx[int(a)] == ws.record_idx[int(b)]
        assert ws.start_s[int(b)] - ws.start_s[int(a)] == pytest.approx(4.0)
        assert int(a) == f
    segs4, _, _ = stitch_segments(ws, signals, 4)
    assert len(segs4) == 7
    segs16, _, _ = stitch_segments(ws, signals, 16)
    assert len(segs16) == 0


def test_breakdowns_handle_unknown_activity_and_nan_motion():
    ws = _wrist_ws()
    rng = np.random.default_rng(0)
    gen = (ws.ecg + rng.normal(0, 0.05, ws.ecg.shape)).astype(np.float32)
    res = evaluate(ws, gen_ecg=gen, low_motion_threshold=1.0)
    assert "unknown" not in set(res.by_activity["activity"])
    assert {"sitting", "walking"} <= set(res.by_activity["activity"])
    # ages 17 -> <18, 18 -> 18–40 (left-closed), NaN excluded
    assert set(res.by_age_group["age_group"]) == {"<18", "18–40"}
    lm = res.low_motion
    assert set(lm["window_s"]) == {4, 8, 16}
    row = lm[(lm["window_s"] == 4) & (lm["method"] == "gen_ecg")].iloc[0]
    all_row = res.hr[(res.hr["window_s"] == 4) & (res.hr["method"] == "gen_ecg")].iloc[0]
    # low-motion = the 12 DaLiA sitting windows; WESAD (NaN motion) and walking are excluded
    assert 0 < row["n"] <= 12
    assert row["coverage_pct"] == pytest.approx(100 * row["n"] / all_row["n"])
    assert 0 < row["coverage_pct"] < 100
    subj = set(res.hr_per_subject["subject"])
    assert subj == {"dalia_S1", "dalia_S2", "wesad_S3"}


def test_low_motion_empty_without_threshold():
    ws = _wrist_ws()
    res = evaluate(ws, gen_ecg=ws.ecg.copy(), low_motion_threshold=None)
    assert len(res.low_motion) == 0
    assert "coverage_pct" in res.low_motion.columns


def test_hard_bar_verdict_columns():
    ws = _wrist_ws()
    res = evaluate(ws, gen_ecg=ws.ecg.copy(), low_motion_threshold=None)
    assert {(s, m) for s, m in zip(res.hr["window_s"], res.hr["method"])} == {
        (s, m) for s in (4, 8, 16) for m in ("gen_ecg", "ppg")
    }
    assert {"mae", "failure_rate", "n"} <= set(res.hr.columns)
    assert set(res.verdict) == {4, 8, 16}
    hr = res.hr.set_index(["window_s", "method"])
    for s, v in res.verdict.items():
        assert v == bool(hr.loc[(s, "gen_ecg"), "mae"] < hr.loc[(s, "ppg"), "mae"])


def test_choose_motion_threshold():
    ws = _wrist_ws()
    # sitting DaLiA motion: 4 x 0.1 and 8 x 0.2
    assert choose_motion_threshold(ws) == pytest.approx(np.percentile([0.1] * 4 + [0.2] * 8, 90))
    with pytest.raises(ValueError):
        choose_motion_threshold(ws, forbid_subjects={"dalia_S2"})
    with pytest.raises(ValueError):
        choose_motion_threshold(ws.select(ws.dataset == "wesad"))


def test_predict_shape():
    ws = _record("a", "dalia", 0, 5, 70)
    torch.manual_seed(0)
    out = predict(AttentionUNet1d(0.125), ws, batch_size=2, device="cpu")
    assert out.shape == (5, WIN)
    assert out.dtype == np.float32


def test_plots_write_pngs_without_warnings(tmp_path):
    ws = _wrist_ws()
    gen = ws.ecg.copy()
    res = evaluate(ws, gen_ecg=gen, low_motion_threshold=None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        paths = plots.plot_overlays(ws, gen, tmp_path)
        paths.append(plots.plot_spectrograms(ws.ecg[0], gen[0], tmp_path / "spectrogram.png"))
        paths.append(plots.plot_hr_bars(res.hr, tmp_path / "hr_bars.png"))
    assert {p.name for p in paths} == {
        "overlay_dalia.png", "overlay_wesad.png", "spectrogram.png", "hr_bars.png"
    }
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)


def test_ppg_hr_uses_same_segments_as_reference():
    # every record has its own constant HR and the window order is shuffled: if PPG segments
    # were not the reference's segments, PPG HR would come from another record's HR
    ws = _wrist_ws()
    ws = ws.select(np.random.default_rng(1).permutation(len(ws.ppg)))
    res = evaluate(ws, gen_ecg=ws.ecg.copy(), low_motion_threshold=None)
    ppg = res.hr[res.hr["method"] == "ppg"]
    assert (ppg["n"] > 0).all()
    assert (ppg["mae"] < 1.0).all()


def test_hr_bars_skip_nan(tmp_path, monkeypatch):
    import pandas as pd
    hr = pd.DataFrame({"window_s": [4, 4, 8, 8], "method": ["gen_ecg", "ppg"] * 2,
                       "mae": [3.0, 5.0, np.nan, 4.0], "failure_rate": 0.0, "n": 10})
    seen = {}
    orig = plots._save

    def spy(fig, path):
        ax = fig.axes[0]
        seen["heights"] = sorted(p.get_height() for p in ax.patches)
        seen["texts"] = [t.get_text() for t in ax.texts]
        return orig(fig, path)

    monkeypatch.setattr(plots, "_save", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        path = plots.plot_hr_bars(hr, tmp_path / "hr_bars.png")
    assert path.exists()
    assert seen["heights"] == [3.0, 4.0, 5.0]  # no 0-height bar for the NaN
    assert seen["texts"] == ["n/a"]


@pytest.fixture
def script_env(tmp_path, monkeypatch):
    wdir = tmp_path / "w"
    _wrist_ws().save(wdir / "dalia_test.npz")
    _record("dalia_S9", "dalia", 0, 4, 70, motion=[0.3] * 4, activity=["sitting"] * 4).save(
        wdir / "dalia_train.npz")
    _record("dalia_S8", "dalia", 0, 4, 70, motion=[0.3] * 4, activity=["sitting"] * 4).save(
        wdir / "dalia_val.npz")
    cfg = ExperimentConfig(name="t", train_sets=["dalia_train"], val_sets=["dalia_val"],
                           width_mult=0.125, use_freq_disc=False, amp=False)
    torch.manual_seed(0)
    tr = CycleGANTrainer.from_config(cfg)
    ckpt = tmp_path / "best.pt"
    torch.save({**{n: m.state_dict() for n, m in tr._nets().items()}, "config": cfg.to_dict()}, ckpt)
    out = tmp_path / "out"

    def run(*extra, sets="dalia_test", ckpt_path=ckpt):
        monkeypatch.setattr(sys, "argv", [
            "evaluate.py", str(ckpt_path), "--sets", sets, "--windows", str(wdir),
            "--out", str(out), "--device", "cpu", *extra,
        ])
        evaluate_script.main()

    return run, out, ckpt, cfg


def test_evaluate_script_end_to_end(script_env):
    run, out, _, _ = script_env
    run("--motion-from", "dalia_train")
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["verdict"]) == {"4", "8", "16"}
    assert summary["low_motion_threshold"] == pytest.approx(0.3)
    for name in ("hr.csv", "waveform.csv", "hr_bars.png", "spectrogram.png", "overlay_dalia.png"):
        assert (out / name).exists()
    ws = WindowSet.load(out.parent / "w" / "dalia_test.npz")
    assert summary["datasets"] == {
        ds: {"n_subjects": len(set(ws.subject[ws.dataset == ds])),
             "n_windows": int((ws.dataset == ds).sum())} for ds in ("dalia", "wesad")}
    assert summary["quality_filter"] is None  # no quality_log.csv next to the windows


def test_evaluate_counts_subjects_and_windows_per_dataset():
    ws = WindowSet.concat([_wrist_ws(), _record("wesad_S2", "wesad", 0, 4, 70)])
    res = evaluate(ws, ws.ecg.copy(), None)
    want = {ds: {"n_subjects": len(set(ws.subject[ws.dataset == ds])),
                 "n_windows": int((ws.dataset == ds).sum())} for ds in ("dalia", "wesad")}
    assert res.datasets == want


def test_script_reports_quality_filter_drops(script_env, tmp_path):
    run, out, _, _ = script_env
    (tmp_path / "w" / "quality_log.csv").write_text(
        "dataset,split,reason,count\n"
        "dalia,test,clipped,3\ndalia,test,nan,2\ndalia,test,ok,40\n"
        "dalia,train,nan,9\nwesad,test,nan,7\n")
    run()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["quality_filter"] == {
        "dalia_test": {"kept": 40, "dropped": {"clipped": 3, "nan": 2}}}


def test_script_empty_test_set_raises(script_env, tmp_path):
    run, out, _, _ = script_env
    ws = WindowSet.load(tmp_path / "w" / "dalia_test.npz")
    ws.select(np.zeros(len(ws.ppg), dtype=bool)).save(tmp_path / "w" / "wesad_test.npz")
    with pytest.raises(ValueError, match="wesad_test.*0 windows"):
        run(sets="dalia_test,wesad_test")
    assert not out.exists()


def test_script_missing_test_set_raises(script_env):
    run, out, _, _ = script_env
    with pytest.raises(FileNotFoundError, match="wesad_test"):
        run(sets="dalia_test,wesad_test")
    assert not out.exists()


def test_script_missing_motion_set_raises(script_env):
    run, _, _, _ = script_env
    with pytest.raises(FileNotFoundError, match="wesad_train"):
        run("--motion-from", "wesad_train")


def test_script_motion_from_must_be_train(script_env):
    run, _, _, _ = script_env
    with pytest.raises(ValueError, match="_train"):
        run("--motion-from", "dalia_val")


def test_script_checkpoint_without_generator_raises(script_env, tmp_path):
    run, out, _, cfg = script_env
    bad = tmp_path / "no_ge.pt"
    torch.save({"G_P": AttentionUNet1d(0.125).state_dict(), "config": cfg.to_dict()}, bad)
    with pytest.raises(KeyError, match="G_E"):
        run(ckpt_path=bad)
    assert not out.exists()


# ---------------------------------------------------------------------- ensemble
def test_ensemble_hr_is_median_ignoring_failures():
    a = np.array([60.0, 70.0, np.nan, np.nan])
    b = np.array([62.0, 90.0, 80.0, np.nan])
    c = np.array([64.0, 71.0, 84.0, np.nan])
    out = ensemble_hr([a, b, c])
    assert out[0] == pytest.approx(62.0)
    assert out[1] == pytest.approx(71.0)  # the 90 outlier is outvoted
    assert out[2] == pytest.approx(82.0)  # median of the two that worked
    assert np.isnan(out[3])               # fails only when every member failed


def test_ensemble_of_identical_members_equals_single():
    ws = _wrist_ws()
    single = evaluate(ws, ws.ecg.copy(), None)
    ens = evaluate(ws, ws.ecg.copy(), None, extra_gen_ecgs=[ws.ecg.copy(), ws.ecg.copy()])
    pd.testing.assert_frame_equal(single.hr, ens.hr)
    assert any("ensemble of 3" in n for n in ens.notes)


def test_ensemble_outvotes_one_bad_member():
    ws = _wrist_ws()
    flat = np.zeros_like(ws.ecg)  # a member that never finds a beat
    good = evaluate(ws, ws.ecg.copy(), None).hr
    ens = evaluate(ws, ws.ecg.copy(), None, extra_gen_ecgs=[ws.ecg.copy(), flat]).hr
    pd.testing.assert_frame_equal(good, ens)


def test_ensemble_rejects_wrong_shape():
    ws = _wrist_ws()
    with pytest.raises(ValueError, match="shape"):
        evaluate(ws, ws.ecg.copy(), None, extra_gen_ecgs=[ws.ecg[:, :100]])


def test_evaluate_script_ensemble_of_two_checkpoints(script_env, tmp_path, monkeypatch):
    run, out, ckpt, cfg = script_env
    torch.manual_seed(1)
    tr = CycleGANTrainer.from_config(cfg)
    ckpt2 = tmp_path / "other.pt"
    torch.save({**{n: m.state_dict() for n, m in tr._nets().items()}, "config": cfg.to_dict()}, ckpt2)
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py", str(ckpt), str(ckpt2), "--sets", "dalia_test",
        "--windows", str(tmp_path / "w"), "--out", str(out), "--device", "cpu"])
    evaluate_script.main()
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["verdict"]) == {"4", "8", "16"}
    assert any("ensemble of 2" in n for n in summary["notes"])
