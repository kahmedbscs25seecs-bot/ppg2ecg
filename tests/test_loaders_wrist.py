import pickle

import numpy as np
import pytest

from ppg2ecg.loaders.dalia import ACTIVITY_LABELS, load_dalia
from ppg2ecg.loaders.wesad import LABELS, load_wesad
from ppg2ecg.records import Record

DUR = 20


def _signal(rng):
    return {
        "wrist": {
            "BVP": rng.normal(size=(64 * DUR, 1)),
            "ACC": rng.normal(size=(32 * DUR, 3)),
        },
        "chest": {"ECG": rng.normal(size=(700 * DUR, 1))},
    }


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def _fake_dalia(root, sid, age, code):
    rng = np.random.default_rng(sid)
    _write(root / f"S{sid}" / f"S{sid}.pkl", {
        "signal": _signal(rng),
        "activity": np.full((4 * DUR, 1), code, dtype=float),
        "questionnaire": {"AGE": age},
    })


def _fake_wesad(root, sid, age, code, readme=True):
    rng = np.random.default_rng(sid)
    _write(root / f"S{sid}" / f"S{sid}.pkl", {
        "signal": _signal(rng),
        "label": np.full(700 * DUR, code, dtype=int),
    })
    if readme:
        (root / f"S{sid}" / f"S{sid}_readme.txt").write_text(
            f"### Subject Info ###\nAge: {age}\nHeight (cm): 180\n")


def test_dalia_record(tmp_path):
    _fake_dalia(tmp_path, 1, 34, 7)
    recs = load_dalia(tmp_path)
    assert len(recs) == 1
    r = recs[0]
    assert isinstance(r, Record)
    assert r.subject_id == "dalia_S1" and r.dataset == "dalia" and r.domain == "wrist"
    assert (r.fs_ppg, r.fs_ecg, r.fs_acc, r.fs_activity) == (64.0, 700.0, 32.0, 4.0)
    assert r.age == 34.0
    assert r.activity[0] == "walking" == ACTIVITY_LABELS[7]
    assert r.ppg.ndim == 1 and r.ecg.ndim == 1 and r.ppg.dtype == np.float64
    assert r.acc.shape == (32 * DUR, 3)
    assert abs(len(r.ecg) / r.fs_ecg - len(r.ppg) / r.fs_ppg) <= 1.0


def test_dalia_sorted_numerically_and_unknown_code(tmp_path):
    _fake_dalia(tmp_path, 10, 30, 1)
    _fake_dalia(tmp_path, 2, 25, 99)
    recs = load_dalia(tmp_path)
    assert [r.subject_id for r in recs] == ["dalia_S2", "dalia_S10"]
    assert recs[0].activity[0] == "unknown"


def test_wesad_record(tmp_path):
    _fake_wesad(tmp_path, 2, 27, 2)
    r = load_wesad(tmp_path)[0]
    assert r.subject_id == "wesad_S2" and r.dataset == "wesad" and r.domain == "wrist"
    assert (r.fs_ppg, r.fs_ecg, r.fs_acc, r.fs_activity) == (64.0, 700.0, 32.0, 700.0)
    assert r.age == 27.0
    assert r.activity[0] == "wesad_stress" == LABELS[2]
    assert r.ppg.ndim == 1 and r.ecg.ndim == 1
    assert abs(len(r.ecg) / r.fs_ecg - len(r.ppg) / r.fs_ppg) <= 1.0


def test_wesad_unknown_label_missing_readme_and_order(tmp_path):
    _fake_wesad(tmp_path, 10, 0, 0, readme=False)
    _fake_wesad(tmp_path, 3, 22, 6)
    recs = load_wesad(tmp_path)
    assert [r.subject_id for r in recs] == ["wesad_S3", "wesad_S10"]
    assert recs[0].activity[0] == "unknown"
    assert np.isnan(recs[1].age)


@pytest.mark.parametrize("loader", [load_dalia, load_wesad])
def test_wrist_loader_without_pickles_raises(loader, tmp_path):
    (tmp_path / "S2").mkdir()  # folder exists but holds no S2.pkl
    with pytest.raises(FileNotFoundError, match="S"):
        loader(tmp_path)
    with pytest.raises(FileNotFoundError):
        loader(tmp_path / "does_not_exist")
