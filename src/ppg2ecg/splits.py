"""Subject-level train/val/test splits (never split a subject across sets)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WRIST_DATASETS = {"dalia", "wesad"}
WRIST_SUBJECTS = 15
WRIST_VAL, WRIST_TEST = 2, 3  # the rest (10 of 15) is train


def make_splits(subjects: dict[str, list[str]], seed: int = 42) -> dict[str, dict[str, list[str]]]:
    """{dataset: [subject ids]} -> {dataset: {"train": [...], "val": [...], "test": [...]}}."""
    out = {}
    for ds, ids in subjects.items():
        ordered = sorted(ids)
        if ds in WRIST_DATASETS and len(ordered) != WRIST_SUBJECTS:
            raise ValueError(f"{ds}: expected {WRIST_SUBJECTS} subjects, got {len(ordered)}")
        perm = np.random.default_rng(seed).permutation(len(ordered))
        shuffled = [ordered[i] for i in perm]
        if ds in WRIST_DATASETS:
            n_val, n_test = WRIST_VAL, WRIST_TEST
        else:
            n_val = n_test = max(1, round(0.1 * len(ordered)))
        out[ds] = {
            "test": shuffled[:n_test],
            "val": shuffled[n_test:n_test + n_val],
            "train": shuffled[n_test + n_val:],
        }
    return out


def save_splits(splits: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=2, sort_keys=True))


def load_splits(path: str | Path) -> dict[str, dict[str, list[str]]]:
    splits = json.loads(Path(path).read_text())
    for ds, d in splits.items():
        seen = set()
        for k in ("train", "val", "test"):
            ids = set(d[k])
            if seen & ids:
                raise ValueError(f"{ds}: subjects appear in more than one split: {sorted(seen & ids)}")
            seen |= ids
    return splits
