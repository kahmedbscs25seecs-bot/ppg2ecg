import numpy as np
import pytest
import torch

from ppg2ecg.augment import add_motion_noise
from ppg2ecg.data import PairedWindows, UnpairedWindows, concat_windowsets
from ppg2ecg.signals import minmax_window
from ppg2ecg.windows import WindowSet


def make_ws(n, rec0=0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 8 * np.pi, 512)
    ppg = np.stack([minmax_window(np.sin(t + rng.uniform(0, 6)) + 0.05 * rng.normal(size=512))
                    for _ in range(n)]).astype(np.float32)
    ecg = np.stack([minmax_window(rng.normal(size=512)) for _ in range(n)]).astype(np.float32)
    return WindowSet(
        ppg=ppg, ecg=ecg,
        subject=np.full(n, "s"), dataset=np.full(n, "d"), domain=np.full(n, "h"),
        start_s=np.arange(n, dtype=float), record_idx=np.full(n, rec0, dtype=int),
        age=np.full(n, np.nan), motion=np.full(n, np.nan), activity=np.full(n, "unknown"),
    )


def test_shapes_and_dtype():
    ws = make_ws(10)
    for ds in (UnpairedWindows(ws, make_ws(7, seed=1)), PairedWindows(ws)):
        p, e = ds[0]
        assert p.shape == (1, 512) and e.shape == (1, 512)
        assert p.dtype == torch.float32 and e.dtype == torch.float32


def test_lengths():
    assert len(UnpairedWindows(make_ws(10), make_ws(7, seed=1))) == 10
    assert len(PairedWindows(make_ws(10))) == 10


def test_unpaired_mostly_not_paired_and_resampled_per_epoch():
    ws = make_ws(100)
    ds = UnpairedWindows(ws, ws, seed=3)
    own = lambda i, e: torch.equal(e, torch.from_numpy(ws.ecg[i]).unsqueeze(0))
    first = [ds[i][1] for i in range(100)]
    assert sum(own(i, first[i]) for i in range(100)) < 20
    ds.set_epoch(1)
    second = [ds[i][1] for i in range(100)]
    assert sum(not torch.equal(a, b) for a, b in zip(first, second)) > 50


def test_unpaired_deterministic_and_wraps():
    ppg, ecg = make_ws(12), make_ws(5, seed=2)
    a, b = UnpairedWindows(ppg, ecg, seed=7), UnpairedWindows(ppg, ecg, seed=7)
    a.set_epoch(4)
    b.set_epoch(4)
    for i in range(12):
        assert torch.equal(a[i][1], b[i][1])
    # every ECG window appears when len(ppg) > len(ecg) (permutation wraps)
    got = {tuple(a[i][1].numpy().ravel()[:3]) for i in range(12)}
    assert len(got) == 5


def test_paired_keeps_pairs():
    ws = make_ws(20)
    ds = PairedWindows(ws)
    for i in range(20):
        p, e = ds[i]
        assert np.array_equal(p.numpy()[0], ws.ppg[i])
        assert np.array_equal(e.numpy()[0], ws.ecg[i])


def test_augment_only_ppg_and_deterministic():
    ws = make_ws(10)
    ds = PairedWindows(ws, augment_p=1.0, seed=5)
    p, e = ds[3]
    assert np.array_equal(e.numpy()[0], ws.ecg[3])
    assert not np.array_equal(p.numpy()[0], ws.ppg[3])
    assert torch.equal(p, PairedWindows(ws, augment_p=1.0, seed=5)[3][0])
    assert float(p.abs().max()) <= 1.0


def test_augment_p_zero_is_identity():
    ws = make_ws(10)
    p, _ = UnpairedWindows(ws, ws, augment_p=0.0)[2]
    assert np.array_equal(p.numpy()[0], ws.ppg[2])


def test_augment_p_fraction():
    ws = make_ws(200)
    ds = PairedWindows(ws, augment_p=0.5, seed=1)
    changed = sum(not np.array_equal(ds[i][0].numpy()[0], ws.ppg[i]) for i in range(200))
    assert 60 < changed < 140


def test_add_motion_noise_properties():
    x = make_ws(1).ppg[0]
    y = add_motion_noise(x, np.random.default_rng(0))
    assert y.shape == x.shape
    assert y.min() >= -1.0 and y.max() <= 1.0
    assert not np.allclose(x, y)
    assert np.array_equal(y, add_motion_noise(x, np.random.default_rng(0)))
    assert not np.array_equal(y, add_motion_noise(x, np.random.default_rng(1)))


def test_concat_windowsets_rebases():
    out = concat_windowsets([make_ws(3, rec0=0), make_ws(4, rec0=0)])
    assert len(out.ppg) == 7
    assert len(np.unique(out.record_idx)) == 2


def test_augmentation_differs_across_epochs_and_paired_set_epoch():
    ws = make_ws(10)
    ds = PairedWindows(ws, augment_p=1.0, seed=5)
    e0 = ds[3][0].clone()
    ds.set_epoch(1)
    assert not torch.equal(e0, ds[3][0])
    ds.set_epoch(0)
    assert torch.equal(e0, ds[3][0])


def test_empty_sets_rejected():
    ws, empty = make_ws(3), make_ws(3).select(np.zeros(3, dtype=bool))
    with pytest.raises(ValueError):
        UnpairedWindows(empty, ws)
    with pytest.raises(ValueError):
        UnpairedWindows(ws, empty)
    with pytest.raises(ValueError):
        PairedWindows(empty)


def test_tensors_do_not_alias_dataset():
    ws = make_ws(3)
    p, e = PairedWindows(ws)[0]
    p.zero_()
    e.zero_()
    assert ws.ppg[0].any() and ws.ecg[0].any()
