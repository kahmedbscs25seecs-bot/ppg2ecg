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


def _recs(n_subjects=15, dur=12, dataset="dalia", domain="wrist"):
    out = []
    for i in range(1, n_subjects + 1):
        ppg, _, _ = make_paired_signal(70, 0.25, 64, dur)
        _, ecg, _ = make_paired_signal(70, 0.25, 700, dur)
        out.append(Record(f"{dataset}_S{i}", dataset, domain, ppg, 64, ecg, 700, 30.0))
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
    save_splits(make_splits({"dalia": [f"dalia_S{i}" for i in range(1, 16)]}), sp)
    with pytest.raises(ValueError, match="dalia_S16"):
        prepare_data.prepare({"dalia": _recs(16)}, tmp_path / "out", sp)


def test_load_all_skips_missing_subfolders(tmp_path, capsys):
    assert prepare_data.load_all(tmp_path) == {}
    assert "WARNING" in capsys.readouterr().out


def test_prepare_adds_new_dataset_without_touching_existing(tmp_path):
    sp = tmp_path / "splits.json"
    prepare_data.prepare({"dalia": _recs()}, tmp_path / "out", sp)
    dalia_before = load_splits(sp)["dalia"]
    bid = _recs(12, dataset="bidmc", domain="hospital")
    prepare_data.prepare({"dalia": _recs(), "bidmc": bid}, tmp_path / "out", sp)
    got = load_splits(sp)
    assert got["dalia"] == dalia_before
    assert got["bidmc"] == make_splits({"bidmc": sorted(r.subject_id for r in bid)})["bidmc"]
    assert set(got) == {"dalia", "bidmc"}


def test_prepare_rejects_split_subject_without_records(tmp_path):
    sp = tmp_path / "splits.json"
    save_splits(make_splits({"dalia": [f"dalia_S{i}" for i in range(1, 16)]}), sp)
    gone = load_splits(sp)["dalia"]["test"][0]
    recs = [r for r in _recs() if r.subject_id != gone]
    with pytest.raises(ValueError, match=gone):
        prepare_data.prepare({"dalia": recs}, tmp_path / "out", sp)
    assert not list((tmp_path / "out").glob("*.npz"))


def test_prepare_rejects_split_with_zero_windows(tmp_path):
    sp = tmp_path / "splits.json"
    save_splits(make_splits({"dalia": [f"dalia_S{i}" for i in range(1, 16)]}), sp)
    val = set(load_splits(sp)["dalia"]["val"])
    recs = _recs()
    for r in recs:
        if r.subject_id in val:
            r.ecg[:] = 0.0  # flat ECG: every window fails quality
    with pytest.raises(ValueError, match="dalia_val"):
        prepare_data.prepare({"dalia": recs}, tmp_path / "out", sp)
    assert not (tmp_path / "out" / "dalia_val.npz").exists()


def test_load_all_raises_when_existing_folder_has_no_data(tmp_path):
    (tmp_path / "WESAD").mkdir()
    with pytest.raises(FileNotFoundError, match="wesad"):
        prepare_data.load_all(tmp_path)


def test_splits_default_is_repo_splits_file():
    args = prepare_data.parse_args(["--raw", "r", "--out", "o"])
    assert args.splits == Path(__file__).resolve().parents[1] / "splits" / "splits.json"
