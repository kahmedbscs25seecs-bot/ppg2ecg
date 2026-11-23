"""Train the PPG->ECG CycleGAN from a YAML experiment config.

Usage: python scripts/train.py configs/e1.yaml --windows data/windows --ckpt checkpoints/e1 [--resume]

Use --resume when restarting a session that died: it continues from <ckpt>/last.pt
(or starts fresh if there is none). Without --resume an existing last.pt is an error.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from ppg2ecg.config import ExperimentConfig
from ppg2ecg.trainer import CycleGANTrainer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--windows", type=Path, required=True, help="directory of {dataset}_{split}.npz")
    ap.add_argument("--ckpt", type=Path, required=True, help="checkpoint/log directory")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    print(f"[{cfg.name}] device={device} amp={cfg.amp and cuda}", flush=True)
    # Seed before building the nets so model init is reproducible (resume restores RNG itself).
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    trainer = CycleGANTrainer.from_config(cfg, device)  # amp is gated on CUDA inside
    best = trainer.fit(cfg, args.windows, args.ckpt, resume=args.resume)
    print(f"[{cfg.name}] best checkpoint: {best}", flush=True)


if __name__ == "__main__":
    main()
