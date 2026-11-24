"""Torch datasets over WindowSets: unpaired (CycleGAN) and paired (L1 fine-tuning)."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import add_motion_noise
from .windows import WindowSet


def concat_windowsets(sets: list[WindowSet]) -> WindowSet:
    return WindowSet.concat(sets, rebase=True)


class _AugmentedPPG(Dataset):
    """Shared PPG fetch with per-item deterministic motion augmentation."""

    def __init__(self, ppg: np.ndarray, augment_p: float, seed: int):
        if len(ppg) == 0:
            raise ValueError("PPG WindowSet is empty")
        self._ppg = ppg
        self.augment_p = augment_p
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self._ppg)

    def _get_ppg(self, i: int) -> torch.Tensor:
        x = self._ppg[i]
        if self.augment_p > 0:
            rng = np.random.default_rng([self.seed, self.epoch, i])
            if rng.random() < self.augment_p:
                x = add_motion_noise(x, rng)
        return self._as_tensor(x)

    @staticmethod
    def _as_tensor(x: np.ndarray) -> torch.Tensor:
        """Copy to float32 [1, N] so tensors never alias dataset memory."""
        return torch.from_numpy(np.array(x, dtype=np.float32, copy=True)).unsqueeze(0)


class UnpairedWindows(_AugmentedPPG):
    """Item i is (ppg[i], ecg[perm[i % n_ecg]]); perm is redrawn by set_epoch."""

    def __init__(self, ppg: WindowSet, ecg: WindowSet, augment_p: float = 0.0, seed: int = 42):
        super().__init__(ppg.ppg, augment_p, seed)
        if len(ecg.ecg) == 0:
            raise ValueError("ECG WindowSet is empty")
        self._ecg = ecg.ecg
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        super().set_epoch(epoch)
        self._perm = np.random.default_rng(self.seed + self.epoch).permutation(len(self._ecg))

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        j = self._perm[i % len(self._perm)]
        return self._get_ppg(i), self._as_tensor(self._ecg[j])


class PairedWindows(_AugmentedPPG):
    """Item i is (ppg[i], ecg[i])."""

    def __init__(self, ws: WindowSet, augment_p: float = 0.0, seed: int = 42):
        super().__init__(ws.ppg, augment_p, seed)
        self._ecg = ws.ecg

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._get_ppg(i), self._as_tensor(self._ecg[i])
