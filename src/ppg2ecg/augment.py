"""Motion-artefact augmentation for clean (hospital) PPG windows."""
from __future__ import annotations

import numpy as np

from .config import FS
from .signals import minmax_window


def add_motion_noise(ppg_w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add baseline wander, spikes and an amplitude drop, then re-normalise to [-1, 1]."""
    n = len(ppg_w)
    t = np.arange(n) / FS
    x = np.asarray(ppg_w, dtype=float).copy()

    # baseline wander: sine 0.1-0.5 Hz, amplitude 0.2-0.8
    x += rng.uniform(0.2, 0.8) * np.sin(
        2 * np.pi * rng.uniform(0.1, 0.5) * t + rng.uniform(0, 2 * np.pi))

    # 0-3 spikes: amplitude 1-3, width 5-20 samples
    for _ in range(int(rng.integers(0, 4))):
        width = int(rng.integers(5, 21))
        start = int(rng.integers(0, n - width + 1))
        sign = rng.choice([-1.0, 1.0])
        x[start:start + width] += sign * rng.uniform(1.0, 3.0) * np.hanning(width + 2)[1:-1]

    # optional amplitude drop: one 0.5-1.5 s segment scaled by 0.2-0.5
    if rng.random() < 0.5:
        length = min(n, int(round(rng.uniform(0.5, 1.5) * FS)))
        start = int(rng.integers(0, n - length + 1))
        x[start:start + length] *= rng.uniform(0.2, 0.5)

    return minmax_window(x)
