import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from conftest import make_paired_signal

from ppg2ecg.records import Record
from ppg2ecg.splits import load_splits, make_splits, save_splits
from ppg2ecg.windows import WindowSet

_SCRIPT = Path(__file__).parents[1] / "scripts" / "prepare_data.py"
_spec = importlib.util.spec_from_file_location("prepare_data", _SCRIPT)
prepare_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prepare_data)


def _recs(n_subjects=15, dur=12):
    out = []
    for i in range(1, n_subjects + 1):
        ppg, _, _ = make_paired_signal(70, 0.25, 64, dur)
        _, ecg, _ = make_paired_signal(70, 0.25, 700, dur)
        out.append(Record(f"dalia_S{i}", "dalia", "wrist", ppg, 64, ecg, 700, 30.0))
    return out


def test_prepare_writes_files_and_creates_splits_once(tmp_path):
    sp = tmp_path / "splits" / "splits.json"
    prepare_data.prepare({"dalia": _recs()}, tmp_path / "out", sp)
    assert sp.exists()
    splits = load_splits(sp)
    for split in ("train", "val", "test"):
        ws = WindowSet.load(tmp_path / "out" / f"dalia_{split}.npz")
        assert set(ws.subject) <= set(splits["dalia"][split])
        assert len(ws.ppg) > 0
    with open(tmp_path / "out" / "quality_log.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert set(rows[0]) == {"dataset", "split", "reason", "count"}
    before = sp.read_text()
    prepare_data.prepare({"dalia": _recs()}, tmp_path / "out", sp)
    assert sp.read_text() == before


def test_prepare_rejects_subject_missing_from_existing_splits(tmp_path):
    sp = tmp_path / "splits.json"
    save_splits(make_splits({"dalia": [f"dalia_S{i}" for i in range(1, 15)]}), sp)
    with pytest.raises(ValueError, match="dalia_S15"):
        prepare_data.prepare({"dalia": _recs()}, tmp_path / "out", sp)


def test_load_all_skips_missing_subfolders(tmp_path, capsys):
    assert prepare_data.load_all(tmp_path) == {}
    assert "WARNING" in capsys.readouterr().out
