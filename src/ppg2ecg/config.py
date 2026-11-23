"""Shared constants and the experiment config for the ppg2ecg pipeline."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from .losses import LossWeights

FS = 128  # common sampling rate (Hz)
WIN = 512  # window length in samples (4 s at 128 Hz)
TRAIN_OVERLAP = 0.1
EVAL_OVERLAP = 0.0
ECG_BAND = (3.0, 45.0)  # Hz
PPG_BAND = (1.0, 8.0)  # Hz


@dataclass
class ExperimentConfig:
    name: str
    train_sets: list[str]  # e.g. ["bidmc_train", "capno_train", "pulsedb_train"]
    val_sets: list[str]  # used for checkpoint selection + logging
    paired: bool = False
    init_from: str | None = None  # checkpoint path to fine-tune from (E2)
    epochs: int = 15
    decay_start_epoch: int = 10
    batch_size: int = 128
    lr: float = 1e-4
    width_mult: float = 0.5
    loss: LossWeights = field(default_factory=LossWeights)
    use_freq_disc: bool = True
    augment_p: float = 0.0
    max_hours: float = 6.0
    amp: bool = True
    max_subjects_per_set: int | None = None  # E2-small: 5
    num_workers: int = 2
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"{path}: unknown config keys {unknown}")
        if isinstance(raw.get("loss"), dict):
            bad = sorted(set(raw["loss"]) - {f.name for f in fields(LossWeights)})
            if bad:
                raise ValueError(f"{path}: unknown loss keys {bad}")
            raw["loss"] = LossWeights(**{k: float(v) for k, v in raw["loss"].items()})
        # PyYAML reads "1e-4" (no dot) as a string; coerce float fields explicitly.
        for k in ("lr", "width_mult", "augment_p", "max_hours"):
            if k in raw:
                raw[k] = float(raw[k])
        return cls(**raw)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)
