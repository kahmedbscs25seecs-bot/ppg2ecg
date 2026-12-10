"""Train the PPG->ECG CycleGAN from a YAML experiment config.

Usage: python scripts/train.py configs/e1.yaml --windows data/windows --ckpt checkpoints/e1
           [--resume] [--mirror DIR] [--init-from PATH]

Use --resume when restarting a session that died: it continues from <ckpt>/last.pt
(or starts fresh if there is none). Without --resume an existing last.pt, or a --mirror
that already holds a run, is an error.
--mirror DIR copies last.pt, best.pt and log.csv into DIR after every epoch (use a
persistent location, e.g. Google Drive on Colab); with --resume and no <ckpt>/last.pt,
the mirror's files are copied back into <ckpt> first. --init-from overrides the
config's init_from (fine-tuning start weights).
Only one training may run in a --ckpt folder at a time (<ckpt>/train.lock): a second
start, e.g. --resume while the first run is still going, is refused.
"""
from __future__ import annotations

import argparse
import dataclasses
import random
from pathlib import Path

import numpy as np
import torch

from ppg2ecg.config import ExperimentConfig
from ppg2ecg.runlock import run_lock
from ppg2ecg.trainer import CycleGANTrainer, _atomic_copy

MIRRORED = ("best.pt", "last.pt", "log.csv")  # best first, as in the trainer


def mirror_checkpoints(src: Path, dst: Path) -> None:
    """Atomically copy the checkpoint files that exist in src into dst."""
    dst.mkdir(parents=True, exist_ok=True)
    for name in MIRRORED:
        if (src / name).exists():
            _atomic_copy(src / name, dst / name)


def restore_from_mirror(ckpt: Path, mirror: Path) -> bool:
    """Copy the mirror into ckpt when ckpt has no last.pt but the mirror does."""
    if (ckpt / "last.pt").exists() or not (mirror / "last.pt").exists():
        return False
    mirror_checkpoints(mirror, ckpt)
    return True


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--windows", type=Path, required=True, help="directory of {dataset}_{split}.npz")
    ap.add_argument("--ckpt", type=Path, required=True, help="checkpoint/log directory")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--mirror", type=Path, default=None,
                    help="persistent directory that receives a copy of the checkpoints every epoch")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="checkpoint to initialise weights from (overrides the config)")
    args = ap.parse_args(argv)
    with run_lock(args.ckpt):
        _train(args)


def _train(args: argparse.Namespace) -> None:
    cfg = ExperimentConfig.from_yaml(args.config)
    if args.init_from is not None:
        cfg = dataclasses.replace(cfg, init_from=str(args.init_from))
    if not args.resume and args.mirror is not None:
        # A new machine has an empty --ckpt, so only the mirror knows the run already exists.
        saved = [n for n in MIRRORED if (args.mirror / n).exists()]
        if saved:
            raise FileExistsError(
                f"{args.mirror} already holds a saved run ({', '.join(saved)}); a fresh start would "
                f"overwrite it. Use --resume to continue it, or rename that folder to train again")
    if args.resume and args.mirror is not None and restore_from_mirror(args.ckpt, args.mirror):
        print(f"[{cfg.name}] restored checkpoints from mirror {args.mirror}", flush=True)
    on_epoch_end = None
    if args.mirror is not None:
        def on_epoch_end(ckpt_dir: Path) -> None:
            mirror_checkpoints(ckpt_dir, args.mirror)

    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    print(f"[{cfg.name}] device={device} amp={cfg.amp and cuda}", flush=True)
    # Seed before building the nets so model init is reproducible (resume restores RNG itself).
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    trainer = CycleGANTrainer.from_config(cfg, device)  # amp is gated on CUDA inside
    best = trainer.fit(cfg, args.windows, args.ckpt, resume=args.resume,
                       on_epoch_end=on_epoch_end)
    print(f"[{cfg.name}] best checkpoint: {best}", flush=True)


if __name__ == "__main__":
    main()
