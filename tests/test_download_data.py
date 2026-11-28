"""Offline tests for scripts/download_data.py (no network)."""
import importlib.util
import zipfile
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[1] / "scripts" / "download_data.py"
_spec = importlib.util.spec_from_file_location("download_data", _SCRIPT)
dd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dd)


def test_bidmc_fix_name_matches_loader_expectation():
    assert dd.bidmc_fix_name("bidmc_07_Fix.txt") == "bidmc07_Fix.txt"
    assert dd.bidmc_fix_name("bidmc_53_Fix.txt") == "bidmc53_Fix.txt"
    assert dd.bidmc_fix_name("bidmc_07_Signals.csv") is None


def test_extract_subjects_keeps_only_subject_files_and_flattens(tmp_path):
    zp = tmp_path / "WESAD.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("WESAD/S2/S2.pkl", b"pkl2")
        z.writestr("WESAD/S2/S2_readme.txt", b"Age: 27")
        z.writestr("WESAD/S2/S2_E4_Data.zip", b"junk")        # skipped
        z.writestr("WESAD/S10/S10.pkl", b"pkl10")
        z.writestr("WESAD/S1/S10.pkl", b"wrong folder")       # skipped: name != folder
        z.writestr("__MACOSX/WESAD/S2/S2.pkl", b"resource")   # skipped
        z.writestr("wesad_readme.pdf", b"doc")                 # skipped
    target = tmp_path / "raw" / "WESAD"
    n = dd.extract_subjects(zp, target)
    assert n == 2
    files = sorted(p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file())
    assert files == ["S10/S10.pkl", "S2/S2.pkl", "S2/S2_readme.txt"]
    assert (target / "S2" / "S2.pkl").read_bytes() == b"pkl2"
    assert dd.extract_subjects(zp, target) == 2  # idempotent re-run


def test_extract_subjects_handles_unnested_zip(tmp_path):
    zp = tmp_path / "PPG_FieldStudy.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("S1/S1.pkl", b"a")
        z.writestr("S15/S15.pkl", b"b")
    assert dd.extract_subjects(zp, tmp_path / "out") == 2


def test_fetch_skips_existing_file_without_network(tmp_path):
    dest = tmp_path / "x.bin"
    dest.write_bytes(b"already here")
    assert dd.fetch("http://invalid.invalid/x.bin", dest) == dest
    assert dest.read_bytes() == b"already here"


def test_parse_args_rejects_unknown_dataset():
    with pytest.raises(SystemExit):
        dd.parse_args(["--raw", "r", "--only", "bidmc,mimic"])


def test_parse_args_defaults_to_all():
    a = dd.parse_args(["--raw", "r"])
    assert a.only == dd.ALL and a.pulsedb_files == dd.PULSEDB_DEFAULT


def test_pulsedb_without_credentials_fails_clearly(tmp_path, monkeypatch):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setattr(dd.Path, "home", lambda: tmp_path)
    with pytest.raises(RuntimeError, match="KAGGLE_USERNAME"):
        dd.get_pulsedb(tmp_path / "raw", ["x.mat"])
