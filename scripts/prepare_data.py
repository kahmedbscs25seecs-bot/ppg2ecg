"""Build windowed PPG/ECG datasets from raw recordings.

Usage: python scripts/prepare_data.py --raw data/raw --out data/windows [--splits splits/splits.json]

Expected raw subfolders: PPG_FieldStudy (dalia), WESAD, bidmc, capnobase, pulsedb.
A missing subfolder prints a warning and that dataset is skipped.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ppg2ecg.config import EVAL_OVERLAP, TRAIN_OVERLAP
from ppg2ecg.loaders.bidmc import load_bidmc
from ppg2ecg.loaders.capnobase import load_capnobase
from ppg2ecg.loaders.dalia import load_dalia
from ppg2ecg.loaders.pulsedb import load_pulsedb
from ppg2ecg.loaders.wesad import load_wesad
from ppg2ecg.splits import load_splits, make_splits, save_splits
from ppg2ecg.windows import build_windows

# dataset name -> (raw subfolder, loader)
DATASETS = {
    "dalia": ("PPG_FieldStudy", load_dalia),
    "wesad": ("WESAD", load_wesad),
    "bidmc": ("bidmc", load_bidmc),
    "capno": ("capnobase", load_capnobase),
    "pulsedb": ("pulsedb", load_pulsedb),
}
OVERLAP = {"train": TRAIN_OVERLAP, "val": EVAL_OVERLAP, "test": EVAL_OVERLAP}


def load_all(raw: Path) -> dict[str, list]:
    """Load every dataset whose subfolder exists; warn about and skip the rest."""
    records = {}
    for name, (sub, loader) in DATASETS.items():
        root = raw / sub
        if not root.is_dir():
            print(f"WARNING: {root} not found, skipping {name}")
            continue
        try:
            records[name] = loader(root)
        except FileNotFoundError as exc:
            print(f"WARNING: {name}: {exc}; skipping")
    return records


def prepare(records: dict[str, list], out: Path, splits_path: Path) -> None:
    """Split by subject and write {dataset}_{split}.npz plus quality_log.csv."""
    splits = load_splits(splits_path) if splits_path.exists() else {}
    new = {ds: sorted({r.subject_id for r in recs}) for ds, recs in records.items()
           if ds not in splits}
    if new:
        # per-dataset rng: identical to a full-data first run; existing entries untouched
        splits.update(make_splits(new))
        save_splits(splits, splits_path)
        print(f"wrote splits for {sorted(new)} to {splits_path}")

    out.mkdir(parents=True, exist_ok=True)
    log_rows = []
    for ds, recs in records.items():
        split_of = {}
        for split, ids in splits.get(ds, {}).items():
            split_of.update({sid: split for sid in ids})
        unknown = sorted({r.subject_id for r in recs} - set(split_of))
        if unknown:
            raise ValueError(f"{ds}: subjects missing from {splits_path}: {unknown}")
        for split in ("train", "val", "test"):
            part = [r for r in recs if split_of[r.subject_id] == split]
            ws, report = build_windows(part, OVERLAP[split])
            ws.save(out / f"{ds}_{split}.npz")
            for reason, count in sorted(report.get(ds, {}).items()):
                log_rows.append((ds, split, reason, count))
            print(f"{ds}_{split}: {len(ws.ppg)} windows from {len(part)} records")

    with open(out / "quality_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "split", "reason", "count"])
        w.writerows(log_rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=Path("splits/splits.json"))
    args = ap.parse_args(argv)
    prepare(load_all(args.raw), args.out, args.splits)


if __name__ == "__main__":
    main()
