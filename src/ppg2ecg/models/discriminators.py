"""Time- and frequency-domain PatchGAN discriminators.

"LayerNorm" is implemented as ``nn.GroupNorm(1, C)``, which normalises over
(C, L) (1-D) or (C, H, W) (2-D) per sample with a per-channel affine.
Outputs are raw patch scores (no sigmoid), for LSGAN losses.
"""
import torch
from torch import nn

from ppg2ecg.models.generator import scaled

DISC_FILTERS = (64, 128, 256, 512)
N_FFT = 255
HOP = 4
N_FRAMES = 128


def log_stft(x: torch.Tensor) -> torch.Tensor:
    """[B,1,512] -> [B,1,128,128] log-magnitude spectrogram (differentiable).

    Computed in float32 even when x is float16 (AMP), as torch.stft needs it.
    """
    x = x.float().squeeze(1)
    window = torch.hann_window(N_FFT, device=x.device, dtype=x.dtype)
    spec = torch.stft(
        x, n_fft=N_FFT, hop_length=HOP, window=window, center=True, return_complex=True
    )
    # |X| = sqrt(re^2 + im^2) has an infinite gradient at 0; add eps inside the sqrt.
    mag = torch.sqrt(spec.real**2 + spec.imag**2 + 1e-20)
    return torch.log(mag + 1e-10)[:, None, :, :N_FRAMES]


class TimeDiscriminator(nn.Module):
    def __init__(self, width_mult: float = 1.0):
        super().__init__()
        layers = []
        in_ch = 1
        for f in DISC_FILTERS:
            c = scaled(f, width_mult)
            layers += [nn.Conv1d(in_ch, c, 16, stride=2, padding=7), nn.GroupNorm(1, c), nn.LeakyReLU(0.2)]
            in_ch = c
        layers.append(nn.Conv1d(in_ch, 1, 16, padding=7))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FreqDiscriminator(nn.Module):
    def __init__(self, width_mult: float = 1.0):
        super().__init__()
        layers = []
        in_ch = 1
        for f in DISC_FILTERS:
            c = scaled(f, width_mult)
            layers += [nn.Conv2d(in_ch, c, 7, stride=2, padding=3), nn.GroupNorm(1, c), nn.LeakyReLU(0.2)]
            in_ch = c
        layers.append(nn.Conv2d(in_ch, 1, 7, padding=3))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(log_stft(x))
