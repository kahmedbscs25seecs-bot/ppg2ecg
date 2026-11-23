"""Attention U-Net generator for 1-D signals of 512 samples in [-1, 1].

Design notes:
- "LayerNorm over (C, L)" is implemented as ``nn.GroupNorm(1, C)``: one group
  normalises over (C, L) per sample, with a per-channel affine. Lengths are fixed
  per layer, so this is equivalent to LayerNorm with channel-wise affine.
- Encoder: 6 blocks, Conv1d(k=16, s=2, p=7), lengths 512 -> 256 -> ... -> 8.
  No norm on block 1. LeakyReLU(0.2).
- Decoder: ConvTranspose1d(k=16, s=2, p=7) exactly doubles the length. After each
  upsampling, the encoder skip of the same length is passed through an additive
  attention gate (Oktay et al.; gating signal = decoder feature) and concatenated.
- Output layer: a final ConvTranspose1d (k=16, s=2, p=7) maps the last
  concatenated features to 1 channel at length 512, followed by tanh. It has no norm.
- No dropout.
"""
import torch
from torch import nn

ENCODER_FILTERS = (64, 128, 256, 512, 512, 512)


def scaled(filters: int, width_mult: float) -> int:
    return max(8, round(filters * width_mult))


class AttentionGate(nn.Module):
    """Additive attention: sigmoid(psi(relu(W_g g + W_x x))) * x."""

    def __init__(self, g_ch: int, x_ch: int, inter_ch: int):
        super().__init__()
        self.w_g = nn.Conv1d(g_ch, inter_ch, 1)
        self.w_x = nn.Conv1d(x_ch, inter_ch, 1)
        self.psi = nn.Conv1d(inter_ch, 1, 1)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        a = torch.sigmoid(self.psi(torch.relu(self.w_g(g) + self.w_x(x))))
        return x * a


class AttentionUNet1d(nn.Module):
    def __init__(self, width_mult: float = 1.0):
        super().__init__()
        ch = [scaled(f, width_mult) for f in ENCODER_FILTERS]
        self.encoders = nn.ModuleList()
        in_ch = 1
        for i, c in enumerate(ch):
            layers = [nn.Conv1d(in_ch, c, 16, stride=2, padding=7)]
            if i > 0:
                layers.append(nn.GroupNorm(1, c))
            layers.append(nn.LeakyReLU(0.2))
            self.encoders.append(nn.Sequential(*layers))
            in_ch = c

        # Decoder stage j upsamples to the length of encoder skip (5 - j), j = 0..4.
        self.ups = nn.ModuleList()
        self.gates = nn.ModuleList()
        in_ch = ch[-1]
        for skip_ch in reversed(ch[:-1]):
            self.ups.append(
                nn.Sequential(
                    nn.ConvTranspose1d(in_ch, skip_ch, 16, stride=2, padding=7),
                    nn.GroupNorm(1, skip_ch),
                    nn.ReLU(),
                )
            )
            self.gates.append(AttentionGate(skip_ch, skip_ch, max(skip_ch // 2, 4)))
            in_ch = 2 * skip_ch
        self.out = nn.ConvTranspose1d(in_ch, 1, 16, stride=2, padding=7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
        skips.pop()  # the bottleneck is not a skip
        for up, gate in zip(self.ups, self.gates):
            x = up(x)
            skip = skips.pop()
            x = torch.cat([x, gate(x, skip)], dim=1)
        return torch.tanh(self.out(x))
