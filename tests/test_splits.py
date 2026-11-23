import pytest

from ppg2ecg.splits import load_splits, make_splits, save_splits

SUBJECTS = {
    "dalia": [f"dalia_S{i}" for i in range(1, 16)],
    "bidmc": [f"bidmc_{i:02d}" for i in range(1, 54)],
}


def test_splits_counts_and_disjoint():
    s = make_splits(SUBJECTS)
    assert [len(s["dalia"][k]) for k in ("train", "val", "test")] == [10, 2, 3]
    assert [len(s["bidmc"][k]) for k in ("train", "val", "test")] == [43, 5, 5]
    for ds, d in s.items():
        assert not (set(d["train"]) & set(d["test"]))
        assert not (set(d["train"]) & set(d["val"]))
        assert not (set(d["val"]) & set(d["test"]))
        assert sorted(d["train"] + d["val"] + d["test"]) == sorted(SUBJECTS[ds])


def test_splits_deterministic():
    assert make_splits(SUBJECTS, seed=42) == make_splits(SUBJECTS, seed=42)
    assert make_splits(SUBJECTS, seed=1) != make_splits(SUBJECTS, seed=2)


def test_splits_independent_of_input_order():
    shuffled = {k: list(reversed(v)) for k, v in SUBJECTS.items()}
    assert make_splits(shuffled) == make_splits(SUBJECTS)


def test_splits_roundtrip(tmp_path):
    s = make_splits(SUBJECTS)
    p = tmp_path / "sub" / "splits.json"
    save_splits(s, p)
    assert load_splits(p) == s
