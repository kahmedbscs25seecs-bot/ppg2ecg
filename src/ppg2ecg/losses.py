"""Losses for the CycleGAN. Adversarial loss is LSGAN (MSE), not the paper's log loss."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class LossWeights:
    alpha: float = 3.0  # time-domain adversarial
    beta: float = 1.0  # frequency-domain adversarial
    lam: float = 30.0  # cycle consistency
    paired: float = 0.0  # optional supervised L1 on paired batches


def lsgan_d_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return 0.5 * (
        F.mse_loss(real_logits, torch.ones_like(real_logits))
        + F.mse_loss(fake_logits, torch.zeros_like(fake_logits))
    )


def lsgan_g_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(fake_logits, torch.ones_like(fake_logits))


def l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(a, b)
