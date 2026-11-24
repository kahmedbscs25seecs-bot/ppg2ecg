import torch

from ppg2ecg.models.discriminators import FreqDiscriminator, TimeDiscriminator, log_stft
from ppg2ecg.models.generator import AttentionUNet1d


def test_generator_shape_and_range():
    y = AttentionUNet1d(0.5)(torch.randn(4, 1, 512))
    assert y.shape == (4, 1, 512) and y.abs().max() <= 1


def test_log_stft_shape_and_grad():
    x = torch.randn(2, 1, 512, requires_grad=True)
    s = log_stft(x)
    assert s.shape == (2, 1, 128, 128)
    s.sum().backward()
    assert x.grad is not None


def test_log_stft_finite_for_zero_input():
    assert torch.isfinite(log_stft(torch.zeros(2, 1, 512))).all()


def test_log_stft_accepts_half_precision_input():
    s = log_stft(torch.randn(1, 1, 512).half())
    assert s.dtype == torch.float32 and torch.isfinite(s).all()


def test_discriminators_patch_outputs():
    t = TimeDiscriminator(0.5)(torch.randn(2, 1, 512))
    f = FreqDiscriminator(0.5)(torch.randn(2, 1, 512))
    assert t.dim() == 3 and t.shape[:2] == (2, 1)
    assert f.dim() == 4 and f.shape[:2] == (2, 1)


def test_all_networks_backpropagate():
    x = torch.randn(2, 1, 512)
    for net in (AttentionUNet1d(0.125), TimeDiscriminator(0.125), FreqDiscriminator(0.125)):
        net(x).mean().backward()
        assert all(p.grad is not None for p in net.parameters())


def test_width_mult_shrinks_parameter_count():
    def n(m):
        return sum(p.numel() for p in m.parameters())

    assert n(AttentionUNet1d(0.5)) < n(AttentionUNet1d(1.0))
