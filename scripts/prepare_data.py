"""Build windowed PPG/ECG datasets from raw recordings.

Usage: python scripts/prepare_data.py --raw data/raw --out data/windows [--splits splits/splits.json]

Expected raw subfolders: PPG_FieldStudy (dalia), WESAD, bidmc, capnobase, pulsedb.
A missing subfolder prints a warning and that dataset is skipped. A subfolder that exists
but holds no data, a split subject without records, or a split left with 0 windows is an
error: a silently missing dataset would change training and the hard bar.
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

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SPLITS = REPO / "splits" / "splits.json"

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
    """Load every dataset whose subfolder exists; warn about and skip the rest.

    A subfolder that exists but yields no data raises (FileNotFoundError naming it)."""
    records = {}
    for name, (sub, loader) in DATASETS.items():
        root = raw / sub
        if not root.is_dir():
            print(f"WARNING: {root} not found, skipping {name}")
            continue
        try:
            records[name] = loader(root)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"{name}: {root} exists but holds no data: {exc}") from exc
        if not records[name]:
            raise FileNotFoundError(f"{name}: no records loaded from {root}")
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
        have = {r.subject_id for r in recs}
        unknown = sorted(have - set(split_of))
        if unknown:
            raise ValueError(f"{ds}: subjects missing from {splits_path}: {unknown}")
        no_records = sorted(set(split_of) - have)
        if no_records:
            raise ValueError(f"{ds}: subjects in {splits_path} have no records: {no_records}")
        built = {}
        for split in ("train", "val", "test"):
            part = [r for r in recs if split_of[r.subject_id] == split]
            ws, report = build_windows(part, OVERLAP[split])
            if len(ws.ppg) == 0:
                raise ValueError(f"{ds}_{split}: 0 windows after quality filtering from "
                                 f"{len(part)} records ({dict(report.get(ds, {}))})")
            built[split] = (ws, report, len(part))
        for split, (ws, report, n_part) in built.items():  # write only once all are non-empty
            ws.save(out / f"{ds}_{split}.npz")
            for reason, count in sorted(report.get(ds, {}).items()):
                log_rows.append((ds, split, reason, count))
            print(f"{ds}_{split}: {len(ws.ppg)} windows from {n_part} records")

    with open(out / "quality_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "split", "reason", "count"])
        w.writerows(log_rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS,
                    help="default: <repo>/splits/splits.json, whatever the working directory")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    prepare(load_all(args.raw), args.out, args.splits)


if __name__ == "__main__":
    main()
