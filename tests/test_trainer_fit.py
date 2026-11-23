import csv
import warnings
import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import make_paired_signal

import ppg2ecg.trainer as trainer_mod
from ppg2ecg.config import FS, WIN, ExperimentConfig
from ppg2ecg.losses import LossWeights
from ppg2ecg.trainer import CycleGANTrainer
from ppg2ecg.windows import WindowSet

REPO = Path(__file__).resolve().parents[1]


def _scale(x):
    return (2 * (x - x.min()) / (x.max() - x.min() + 1e-8) - 1).astype(np.float32)


def _windowset(n_subjects: int, per_subject: int, hr0: float) -> WindowSet:
    ppg, ecg, subj, rec, start = [], [], [], [], []
    for s in range(n_subjects):
        p, e, _ = make_paired_signal(hr0 + 7 * s, 0.2, FS, per_subject * WIN / FS)
        for k in range(per_subject):
            ppg.append(_scale(p[k * WIN:(k + 1) * WIN]))
            ecg.append(_scale(e[k * WIN:(k + 1) * WIN]))
            subj.append(f"s{s}")
            rec.append(s)
            start.append(k * WIN / FS)
    n = len(ppg)
    return WindowSet(
        ppg=np.stack(ppg), ecg=np.stack(ecg), subject=np.array(subj), dataset=np.full(n, "bidmc"),
        domain=np.full(n, "hospital"), start_s=np.array(start), record_idx=np.array(rec),
        age=np.full(n, np.nan), motion=np.full(n, np.nan), activity=np.full(n, "unknown"),
    )


@pytest.fixture
def wdir(tmp_path):
    d = tmp_path / "w"
    _windowset(2, 20, 65).save(d / "bidmc_train.npz")  # 40 windows
    _windowset(2, 6, 70).save(d / "bidmc_val.npz")  # 12 windows
    return d


def cfg(**kw):
    base = dict(name="t", train_sets=["bidmc_train"], val_sets=["bidmc_val"], epochs=2,
                decay_start_epoch=0, batch_size=8, width_mult=0.125, amp=False, num_workers=0)
    base.update(kw)
    return ExperimentConfig(**base)


def _trainer(c):
    torch.manual_seed(0)
    return CycleGANTrainer.from_config(c)


def _log_epochs(ckpt):
    with open(ckpt / "log.csv", newline="") as f:
        return [int(r["epoch"]) for r in csv.DictReader(f)]


def _load(p):
    return torch.load(p, weights_only=False)


def test_fit_two_epochs_writes_checkpoints(wdir, tmp_path):
    c = cfg(epochs=2)
    best = _trainer(c).fit(c, wdir, tmp_path / "c", resume=False)
    assert (tmp_path / "c" / "last.pt").exists() and best.exists()
    assert best == tmp_path / "c" / "best.pt"
    last = _load(tmp_path / "c" / "last.pt")
    assert last["epoch"] == 2 and last["config"]["name"] == "t"
    assert _log_epochs(tmp_path / "c") == [1, 2]


def test_resume_false_with_existing_last_raises(wdir, tmp_path):
    c = cfg(epochs=1)
    _trainer(c).fit(c, wdir, tmp_path / "c", resume=False)
    with pytest.raises(FileExistsError):
        _trainer(c).fit(c, wdir, tmp_path / "c", resume=False)


def test_resume_continues_epoch_and_lr(wdir, tmp_path):
    c = cfg(epochs=3, decay_start_epoch=0)
    ck = tmp_path / "c"
    _trainer(c).fit(c, wdir, ck, resume=False, max_epochs_this_run=1)  # session "dies"
    saved = _load(ck / "last.pt")
    assert saved["epoch"] == 1
    saved_lr = saved["opt_G"]["param_groups"][0]["lr"]
    assert saved_lr == pytest.approx(1e-4 * 2 / 3)

    t = _trainer(c)
    t.fit(c, wdir, ck, resume=True, max_epochs_this_run=0)  # restore only
    assert t.opt_G.param_groups[0]["lr"] == pytest.approx(saved_lr)
    assert t.opt_D.param_groups[0]["lr"] == pytest.approx(saved_lr)
    for k, v in saved["G_E"].items():
        assert torch.equal(t.G_E.state_dict()[k], v)

    _trainer(c).fit(c, wdir, ck, resume=True)
    assert _load(ck / "last.pt")["epoch"] == 3
    assert _log_epochs(ck) == [1, 2, 3]


def test_resume_matches_uninterrupted_run(wdir, tmp_path):
    c = cfg(epochs=2)
    _trainer(c).fit(c, wdir, tmp_path / "a", resume=False)
    _trainer(c).fit(c, wdir, tmp_path / "b", resume=False, max_epochs_this_run=1)
    _trainer(c).fit(c, wdir, tmp_path / "b", resume=True)
    a, b = _load(tmp_path / "a" / "last.pt"), _load(tmp_path / "b" / "last.pt")
    for k in a["G_E"]:
        assert torch.equal(a["G_E"][k], b["G_E"][k])


def test_time_budget_stops_and_saves(wdir, tmp_path):
    c = cfg(epochs=3, max_hours=1e-6)
    best = _trainer(c).fit(c, wdir, tmp_path / "c", resume=False)
    last = _load(tmp_path / "c" / "last.pt")
    assert last["epoch"] == 1 and last["elapsed_hours"] > 0
    assert best.exists()


def test_finetune_loads_init_weights(wdir, tmp_path):
    c = cfg(epochs=1)
    src = tmp_path / "src"
    _trainer(c).fit(c, wdir, src, resume=False)
    src_state = _load(src / "last.pt")

    c2 = cfg(epochs=1, init_from=str(src / "last.pt"), paired=True, loss=LossWeights(paired=10))
    torch.manual_seed(123)  # different init than the source run
    t = CycleGANTrainer.from_config(c2)
    with pytest.warns(UserWarning, match="finite"):  # no epoch ran, so no validation yet
        t.fit(c2, wdir, tmp_path / "ft", resume=False, max_epochs_this_run=0)
    for name in ("G_E", "G_P", "D_tE", "D_fP"):
        for k, v in src_state[name].items():
            assert torch.equal(getattr(t, name).state_dict()[k], v)
    ft = _load(tmp_path / "ft" / "last.pt")
    assert ft["epoch"] == 0
    assert ft["opt_G"]["param_groups"][0]["lr"] == pytest.approx(1e-4)  # fresh optimiser


def test_nan_val_mae_never_becomes_best(wdir, tmp_path, monkeypatch):
    seq = iter([float("nan"), 5.0, float("nan")])
    monkeypatch.setattr(trainer_mod, "hr_mae",
                        lambda *a, **k: {"mae": next(seq), "failure_rate": 0.0, "n": 1})
    c = cfg(epochs=3)
    best = _trainer(c).fit(c, wdir, tmp_path / "c", resume=False)
    b = _load(best)
    assert b["epoch"] == 2 and b["best_val"] == 5.0


def test_all_nan_val_saves_last_as_best_with_warning(wdir, tmp_path, monkeypatch):
    monkeypatch.setattr(trainer_mod, "hr_mae",
                        lambda *a, **k: {"mae": float("nan"), "failure_rate": float("nan"), "n": 0})
    c = cfg(epochs=1)
    with pytest.warns(UserWarning, match="finite"):
        best = _trainer(c).fit(c, wdir, tmp_path / "c", resume=False)
    assert _load(best)["epoch"] == 1


def test_missing_set_skipped_with_warning_and_no_train_set_raises(wdir, tmp_path):
    c = cfg(epochs=1, train_sets=["bidmc_train", "pulsedb_train"])
    with pytest.warns(UserWarning, match="pulsedb_train"):
        _trainer(c).fit(c, wdir, tmp_path / "c", resume=False)
    c = cfg(epochs=1, train_sets=["pulsedb_train"])
    with pytest.raises(FileNotFoundError), pytest.warns(UserWarning, match="pulsedb_train"):
        _trainer(c).fit(c, wdir, tmp_path / "d", resume=False)


def test_max_subjects_per_set_keeps_first_sorted_subjects(wdir):
    ws = trainer_mod.load_sets(["bidmc_train"], wdir, max_subjects_per_set=1)
    assert set(ws.subject) == {"s0"} and len(ws.ppg) == 20


def test_from_yaml_parses_nested_loss_and_rejects_unknown(tmp_path):
    e1 = ExperimentConfig.from_yaml(REPO / "configs" / "e1.yaml")
    assert e1.train_sets == ["bidmc_train", "capno_train", "pulsedb_train"]
    assert e1.val_sets == ["bidmc_val", "capno_val", "pulsedb_val"]
    assert (e1.paired, e1.width_mult, e1.epochs, e1.decay_start_epoch) == (False, 0.5, 15, 10)
    assert isinstance(e1.loss, LossWeights) and isinstance(e1.lr, float)

    good = tmp_path / "g.yaml"
    good.write_text("name: x\ntrain_sets: [a]\nval_sets: [b]\nlr: 1e-5\nloss: {paired: 10}\n")
    g = ExperimentConfig.from_yaml(good)
    assert g.lr == 1e-5 and g.loss == dataclasses.replace(LossWeights(), paired=10.0)

    bad = tmp_path / "b.yaml"
    bad.write_text("name: x\ntrain_sets: [a]\nval_sets: [b]\nepoch: 3\n")
    with pytest.raises(ValueError, match="epoch"):
        ExperimentConfig.from_yaml(bad)
    bad.write_text("name: x\ntrain_sets: [a]\nval_sets: [b]\nloss: {gamma: 1}\n")
    with pytest.raises(ValueError, match="gamma"):
        ExperimentConfig.from_yaml(bad)


@pytest.mark.parametrize("overrides, match", [
    ({"paired": "true"}, "paired"),
    ({"paired": "true", "loss": "{paired: 0}"}, "paired"),
    ({"val_sets": "[a_val, bidmc_test]"}, "_test"),
    ({"train_sets": "[bidmc_test]"}, "_test"),
    ({"epochs": "5", "decay_start_epoch": "6"}, "decay_start_epoch"),
    ({"decay_start_epoch": "-1"}, "decay_start_epoch"),
    ({"epochs": "0", "decay_start_epoch": "0"}, "positive"),
    ({"batch_size": "0"}, "positive"),
    ({"loss": "3"}, "mapping"),
])
def test_from_yaml_rejects_unsafe_values(tmp_path, overrides, match):
    keys = {"name": "x", "train_sets": "[a_train]", "val_sets": "[a_val]", **overrides}
    p = tmp_path / "c.yaml"
    p.write_text("".join(f"{k}: {v}\n" for k, v in keys.items()))
    with pytest.raises(ValueError, match=match):
        ExperimentConfig.from_yaml(p)


def test_paired_epoch_trains_paired_l1(wdir, tmp_path):
    c = cfg(epochs=2, paired=True, loss=LossWeights(paired=10))
    _trainer(c).fit(c, wdir, tmp_path / "c", resume=False, max_epochs_this_run=1)
    with open(tmp_path / "c" / "log.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and float(rows[0]["paired_l1"]) > 0


def test_fit_rejects_trainer_cfg_mismatch(wdir, tmp_path):
    c = cfg(epochs=1)
    for t in (CycleGANTrainer(0.125, c.loss, c.use_freq_disc, lr=2e-4),
              CycleGANTrainer(0.125, LossWeights(lam=1.0), c.use_freq_disc, lr=c.lr),
              CycleGANTrainer(0.125, c.loss, use_freq_disc=False, lr=c.lr)):
        with pytest.raises(ValueError, match="from_config"):
            t.fit(c, wdir, tmp_path / "c", resume=False)


def test_resume_warns_on_config_change_except_max_hours(wdir, tmp_path):
    c = cfg(epochs=2)
    ck = tmp_path / "c"
    _trainer(c).fit(c, wdir, ck, resume=False, max_epochs_this_run=1)
    c_hours = cfg(epochs=2, max_hours=12.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _trainer(c_hours).fit(c_hours, wdir, ck, resume=True, max_epochs_this_run=0)
    c_seed = cfg(epochs=2, seed=7)
    with pytest.warns(UserWarning, match="seed"):
        _trainer(c_seed).fit(c_seed, wdir, ck, resume=True, max_epochs_this_run=0)


def test_best_saved_before_last_and_ref_hr_cached(wdir, tmp_path, monkeypatch):
    calls = []
    real_hr_series = trainer_mod.hr_series
    monkeypatch.setattr(trainer_mod, "hr_series", lambda s, *a, **k: calls.append(1) or real_hr_series(s, *a, **k))
    seq = iter([5.0, 4.0])
    monkeypatch.setattr(trainer_mod, "hr_mae",
                        lambda *a, **k: {"mae": next(seq), "failure_rate": 0.0, "n": 1})
    c = cfg(epochs=2)
    t = _trainer(c)
    saved = []
    real_save = t.save
    t.save = lambda path, *a, **k: saved.append(Path(path).name) or real_save(path, *a, **k)
    t.fit(c, wdir, tmp_path / "c", resume=False)
    assert saved == ["best.pt", "last.pt", "best.pt", "last.pt"]
    assert len(calls) == 3  # real-ECG HR once + generated HR per epoch
