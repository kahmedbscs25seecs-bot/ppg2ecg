"""Evaluate a PPG->ECG checkpoint on test window sets: tables, summary.json and plots.

Usage: python scripts/evaluate.py <ckpt> [<ckpt> ...] --sets dalia_test,wesad_test --windows data/windows
           --out outputs/<exp>/<split> [--motion-from dalia_train] [--device cpu]

Several checkpoints = an ensemble: the generated-ECG HR of each segment is the median of
the members' HRs; waveform metrics and plots are those of the first checkpoint.

The hard bar is `verdict` in summary.json: generated-ECG HR MAE < wrist-PPG HR MAE over
ALL windows, per window length. Low-motion numbers are secondary (see coverage_pct).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from ppg2ecg import plots
from ppg2ecg.config import ExperimentConfig
from ppg2ecg.evaluate import choose_motion_threshold, evaluate, predict
from ppg2ecg.losses import LossWeights
from ppg2ecg.metrics import rmse
from ppg2ecg.trainer import CycleGANTrainer, _load_ckpt, load_sets


def config_from_checkpoint(state: dict) -> ExperimentConfig:
    raw = dict(state["config"])
    raw["loss"] = LossWeights(**raw["loss"])
    return ExperimentConfig(**raw)


def require_sets(names: list[str], windows_dir: Path) -> None:
    """Every named set must exist and hold windows: else the verdict silently changes."""
    missing = [n for n in names if not (Path(windows_dir) / f"{n}.npz").exists()]
    if missing:
        raise FileNotFoundError(f"window sets {missing} not found in {windows_dir}")
    empty = []
    for n in names:
        with np.load(Path(windows_dir) / f"{n}.npz", allow_pickle=False) as z:
            if len(z["subject"]) == 0:
                empty.append(n)
    if empty:
        raise ValueError(f"window sets {empty} in {windows_dir} have 0 windows")


def quality_filter(windows_dir: Path, sets: list[str]) -> dict | None:
    """{set: {"kept": n, "dropped": {reason: n}}} from quality_log.csv; None if absent."""
    log = Path(windows_dir) / "quality_log.csv"
    if not log.exists():
        return None
    out: dict[str, dict] = {}
    with open(log, newline="") as f:
        for row in csv.DictReader(f):
            name = f"{row['dataset']}_{row['split']}"
            if name not in sets:
                continue
            entry = out.setdefault(name, {"kept": 0, "dropped": {}})
            if row["reason"] == "ok":
                entry["kept"] += int(row["count"])
            else:
                entry["dropped"][row["reason"]] = int(row["count"])
    return out


def build_generator(ckpt: Path, device: str):
    """G_E (PPG->ECG) from a checkpoint, loaded strictly; raises if it holds no G_E."""
    state = _load_ckpt(ckpt)
    if "G_E" not in state:
        raise KeyError(f"{ckpt} holds no 'G_E' weights; not a PPG->ECG checkpoint")
    trainer = CycleGANTrainer.from_config(config_from_checkpoint(state), device)
    trainer.G_E.load_state_dict(state["G_E"], strict=True)
    return trainer.G_E


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ckpt", type=Path, nargs="+", help="one checkpoint, or several for an ensemble")
    ap.add_argument("--sets", required=True, help="comma-separated, e.g. dalia_test,wesad_test")
    ap.add_argument("--windows", type=Path, required=True, help="directory of {dataset}_{split}.npz")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--motion-from", default=None,
                    help="TRAIN set for the low-motion threshold, e.g. dalia_train")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    sets = [s.strip() for s in args.sets.split(",") if s.strip()]
    motion_sets = [s.strip() for s in (args.motion_from or "").split(",") if s.strip()]
    not_train = [s for s in motion_sets if not s.endswith("_train")]
    if not_train:
        raise ValueError(f"--motion-from must name training sets (*_train), got {not_train}")
    require_sets(sets + motion_sets, args.windows)
    generators = [build_generator(c, args.device) for c in args.ckpt]

    ws = load_sets(sets, args.windows)

    threshold = None
    if motion_sets:
        train_ws = load_sets(motion_sets, args.windows)
        threshold = choose_motion_threshold(train_ws, forbid_subjects=set(ws.subject))
        print(f"low-motion threshold from {args.motion_from}: {threshold:.4f}", flush=True)
    else:
        print("no --motion-from: low-motion table skipped", flush=True)

    gens = [predict(G, ws, args.batch_size, args.device) for G in generators]
    gen = gens[0]
    if len(gens) > 1:
        print(f"ensemble of {len(gens)}: " + ", ".join(str(c) for c in args.ckpt), flush=True)
    res = evaluate(ws, gen, threshold, extra_gen_ecgs=gens[1:])
    res.quality_filter = quality_filter(args.windows, sets)
    res.to_dir(args.out)

    plots.plot_overlays(ws, gen, args.out)
    err = np.array([rmse(a, b) for a, b in zip(ws.ecg, gen)])
    i = int(np.argsort(err, kind="stable")[len(err) // 2])  # median-RMSE window
    plots.plot_spectrograms(ws.ecg[i], gen[i], args.out / "spectrogram.png")
    plots.plot_hr_bars(res.hr, args.out / "hr_bars.png")

    for ds, n in res.datasets.items():
        print(f"{ds}: {n['n_subjects']} subjects, {n['n_windows']} windows")
    print(res.hr.to_string(index=False))
    for s, ok in res.verdict.items():
        print(f"hard bar @ {s:>2} s (all windows): {'PASS' if ok else 'FAIL'}")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
