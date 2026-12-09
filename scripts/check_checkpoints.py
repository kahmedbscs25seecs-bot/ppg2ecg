"""List every saved run and what its best.pt / last.pt really contain (read-only).

Usage: python scripts/check_checkpoints.py /content/drive/MyDrive/ppg2ecg/ckpt
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

from ppg2ecg.trainer import _load_ckpt


def describe(path: Path) -> str:
    """One line: which run wrote the checkpoint, at which epoch, with which score."""
    saved = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    s = _load_ckpt(path)
    cfg = s["config"]
    line = (f"{path.name:8s} run={cfg['name']} epoch={s['epoch']}/{cfg['epochs']} "
            f"best_val_hr_mae={s['best_val']:.2f} beta={cfg['loss']['beta']} saved={saved} UTC")
    return line + (f"\n           started from {cfg['init_from']}" if cfg.get("init_from") else "")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path, help="folder that holds one sub-folder per run")
    args = ap.parse_args(argv)
    for run in sorted(p for p in args.root.iterdir() if p.is_dir()):
        print(f"== {run.name}")
        for name in ("best.pt", "last.pt"):
            if (run / name).exists():
                try:
                    print("  ", describe(run / name))
                except Exception as e:  # keep listing the other runs
                    print(f"   {name}: cannot read ({type(e).__name__}: {e})")
            else:
                print(f"   {name}: missing")
        if (run / "log.csv").exists():
            with open(run / "log.csv", newline="") as f:
                rows = [(r["epoch"], f"{float(r['val_hr_mae']):.1f}") for r in csv.DictReader(f)]
            print("   log (epoch:val_hr_mae):", " ".join(f"{e}:{v}" for e, v in rows))


if __name__ == "__main__":
    main()
