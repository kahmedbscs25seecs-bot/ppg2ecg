import numpy as np
import pytest
import torch
from conftest import make_paired_signal

from ppg2ecg.losses import LossWeights, l1, lsgan_d_loss, lsgan_g_loss
from ppg2ecg.trainer import CycleGANTrainer


def _batch():
    torch.manual_seed(0)
    return torch.randn(4, 1, 512).tanh(), torch.randn(4, 1, 512).tanh()


def test_lsgan_losses():
    one, zero = torch.ones(2, 1, 3), torch.zeros(2, 1, 3)
    assert lsgan_d_loss(one, zero).item() == 0.0
    assert lsgan_d_loss(zero, one).item() == 1.0
    assert lsgan_g_loss(one).item() == 0.0
    assert l1(one, zero).item() == 1.0


def test_train_step_returns_finite_losses():
    p, e = _batch()
    out = CycleGANTrainer(0.25, LossWeights()).train_step(p, e, paired=False)
    assert {"g_total", "d_total", "cyc", "adv_t", "adv_f", "paired_l1"} <= out.keys()
    assert all(isinstance(v, float) and np.isfinite(v) for v in out.values())


def test_paired_term_only_when_enabled():
    p, e = _batch()
    assert CycleGANTrainer(0.25, LossWeights()).train_step(p, e, paired=True)["paired_l1"] == 0
    assert CycleGANTrainer(0.25, LossWeights(paired=10)).train_step(p, e, paired=False)["paired_l1"] == 0
    assert CycleGANTrainer(0.25, LossWeights(paired=10)).train_step(p, e, paired=True)["paired_l1"] > 0


def test_no_freq_disc_skips_freq_terms():
    p, e = _batch()
    t = CycleGANTrainer(0.25, LossWeights(), use_freq_disc=False)
    assert t.D_fE is None and t.D_fP is None
    out = t.train_step(p, e, paired=False)
    assert out["adv_f"] == 0
    opt_d_params = {id(q) for g in t.opt_D.param_groups for q in g["params"]}
    assert all(id(q) in opt_d_params for q in list(t.D_tE.parameters()) + list(t.D_tP.parameters()))


def test_discriminators_unfrozen_after_step():
    p, e = _batch()
    t = CycleGANTrainer(0.25, LossWeights())
    t.train_step(p, e, paired=False)
    assert all(q.requires_grad for q in t.D_tE.parameters())


def test_overfit_tiny_batch_reduces_cycle_loss():
    torch.manual_seed(0)
    pairs = [make_paired_signal(70 + 3 * i, 0.2, 128, 4.0) for i in range(8)]
    ppg = torch.tensor(np.stack([a[:512] for a, _, _ in pairs]), dtype=torch.float32)[:, None]
    ecg = torch.tensor(np.stack([b[:512] for _, b, _ in pairs]), dtype=torch.float32)[:, None]

    def scale(x):
        lo = x.amin(-1, keepdim=True)
        hi = x.amax(-1, keepdim=True)
        return 2 * (x - lo) / (hi - lo + 1e-8) - 1

    ppg, ecg = scale(ppg), scale(ecg)
    t = CycleGANTrainer(0.125, LossWeights())
    first = t.train_step(ppg, ecg, paired=False)["cyc"]
    for _ in range(49):
        last = t.train_step(ppg, ecg, paired=False)["cyc"]
    assert last < 0.5 * first


def test_step_reports_time_and_freq_disc_losses():
    p, e = _batch()
    out = CycleGANTrainer(0.25, LossWeights()).train_step(p, e, paired=False)
    assert out["d_total"] == pytest.approx(out["d_t"] + out["d_f"], rel=1e-5)
    assert out["d_f"] > 0
    out = CycleGANTrainer(0.25, LossWeights(), use_freq_disc=False).train_step(p, e, paired=False)
    assert out["d_f"] == 0 and out["d_total"] == pytest.approx(out["d_t"])


def test_discriminators_unfrozen_when_generator_step_raises():
    p, e = _batch()
    t = CycleGANTrainer(0.25, LossWeights())

    def boom(*a, **k):
        raise RuntimeError("boom")

    t.G_E.forward = boom
    with pytest.raises(RuntimeError):
        t.train_step(p, e, paired=False)
    assert all(q.requires_grad for d in t.discriminators for q in d.parameters())
