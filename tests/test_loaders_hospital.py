import h5py
import numpy as np
import pytest
import scipy.io
import wfdb

from ppg2ecg.loaders.bidmc import load_bidmc
from ppg2ecg.loaders.capnobase import load_capnobase
from ppg2ecg.loaders.pulsedb import load_pulsedb


def _fake_bidmc(root, num, age_line):
    rng = np.random.default_rng(num)
    sig = rng.normal(size=(125 * 10, 3))
    wfdb.wrsamp(f"bidmc{num:02d}", fs=125, units=["pm", "NU", "mV"],
                sig_name=["RESP,", "PLETH,", "II,"], p_signal=sig,
                write_dir=str(root), fmt=["16"] * 3)
    if age_line is not None:
        (root / f"bidmc{num:02d}_Fix.txt").write_text(
            f"Subject: {num}\n{age_line}\nGender: M\n")


def test_bidmc(tmp_path):
    _fake_bidmc(tmp_path, 1, "Age: 64")
    _fake_bidmc(tmp_path, 2, "Age: 90+")
    _fake_bidmc(tmp_path, 3, None)
    recs = load_bidmc(tmp_path)
    assert [r.subject_id for r in recs] == ["bidmc_01", "bidmc_02", "bidmc_03"]
    r = recs[0]
    assert (r.dataset, r.domain) == ("bidmc", "hospital")
    assert r.fs_ppg == 125 and r.fs_ecg == 125
    assert r.ppg.shape == (1250,) and r.ecg.shape == (1250,)
    assert r.age == 64.0
    assert recs[1].age == 90.0
    assert np.isnan(recs[2].age)


def test_bidmc_picks_channels_by_name(tmp_path):
    rng = np.random.default_rng(0)
    sig = rng.normal(size=(500, 3))
    wfdb.wrsamp("bidmc01", fs=125, units=["mV", "NU", "pm"],
                sig_name=["II", "RESP", "PLETH"], p_signal=sig,
                write_dir=str(tmp_path), fmt=["16"] * 3)
    (r,) = load_bidmc(tmp_path)
    assert np.allclose(r.ecg, sig[:, 0], atol=1e-2)
    assert np.allclose(r.ppg, sig[:, 2], atol=1e-2)


def _fake_capno(root, sid, age, v73=False):
    rng = np.random.default_rng(sid)
    n = 300 * 10
    path = root / f"{sid:04d}_8min.mat"
    if v73:
        with h5py.File(path, "w", userblock_size=512) as f:
            f["signal/pleth/y"] = rng.normal(size=(1, n))
            f["signal/ecg/y"] = rng.normal(size=(1, n))
            f["param/samplingrate/pleth"] = 300.0
            f["param/samplingrate/ecg"] = 300.0
            f["meta/subject/age"] = age
        with open(path, "r+b") as fh:  # MATLAB v7.3 header: scipy then raises NotImplementedError
            fh.write(b"MATLAB 7.3 MAT-file".ljust(124, b" ") + bytes([0, 2]) + b"IM")
        return
    scipy.io.savemat(path, {
        "signal": {"pleth": {"y": rng.normal(size=n)}, "ecg": {"y": rng.normal(size=n)}},
        "param": {"samplingrate": {"pleth": 300.0, "ecg": 300.0}},
        "meta": {"subject": {"age": age}},
    })


def test_capnobase(tmp_path):
    _fake_capno(tmp_path, 9, 7.0)
    _fake_capno(tmp_path, 105, 41.0)
    recs = load_capnobase(tmp_path)
    assert [r.subject_id for r in recs] == ["capno_0009", "capno_0105"]
    r = recs[0]
    assert (r.dataset, r.domain) == ("capno", "hospital")
    assert r.fs_ppg == 300 and r.fs_ecg == 300
    assert r.ppg.shape == (3000,) and r.ecg.shape == (3000,)
    assert r.age == 7.0


def test_capnobase_v73_fallback(tmp_path):
    _fake_capno(tmp_path, 12, 33.0, v73=True)
    (r,) = load_capnobase(tmp_path)
    assert r.subject_id == "capno_0012"
    assert r.ppg.shape == (3000,) and r.ecg.shape == (3000,)
    assert r.fs_ppg == 300 and r.age == 33.0


def _fake_pulsedb(path, subjects, transposed=False):
    """subjects: list of (id, age, n_segments)."""
    ids, ages, srcs = [], [], []
    for sid, age, n in subjects:
        ids += [sid] * n
        ages += [age] * n
        srcs += ["VitalDB"] * n
    total = len(ids)
    rng = np.random.default_rng(total)
    sigs = rng.normal(size=(total, 3, 1250))
    with h5py.File(path, "w") as f:
        g = f.create_group("Subset")
        g["Signals"] = np.transpose(sigs, (2, 1, 0)) if transposed else sigs
        g["Subject"] = np.array(ids, dtype="S8")
        g["Age"] = np.array(ages, dtype=float)
        g["Source"] = np.array(srcs, dtype="S8")
    return sigs


def test_pulsedb_records(tmp_path):
    sigs = _fake_pulsedb(tmp_path / "a.mat", [("p00001", 30.0, 3), ("p00002", 70.0, 2)])
    recs = load_pulsedb(tmp_path)
    assert len(recs) == 5
    assert {r.subject_id for r in recs} == {"pulsedb_p00001", "pulsedb_p00002"}
    r = recs[0]
    assert (r.dataset, r.domain) == ("pulsedb", "hospital")
    assert r.fs_ppg == 125 and r.fs_ecg == 125
    assert r.ppg.shape == (1250,) and r.ecg.shape == (1250,)
    assert np.allclose(r.ecg, sigs[0, 0]) and np.allclose(r.ppg, sigs[0, 1])
    assert r.age == 30.0


def test_pulsedb_transposed_layout(tmp_path):
    sigs = _fake_pulsedb(tmp_path / "a.mat", [("p1", 50.0, 2)], transposed=True)
    recs = load_pulsedb(tmp_path)
    assert len(recs) == 2
    assert np.allclose(recs[1].ecg, sigs[1, 0]) and np.allclose(recs[1].ppg, sigs[1, 1])


def test_pulsedb_balancing_and_caps(tmp_path):
    young = [(f"y{i}", 25.0, 5) for i in range(6)]
    mid = [(f"m{i}", 50.0, 5) for i in range(6)]
    old = [(f"o{i}", 75.0, 5) for i in range(6)]
    _fake_pulsedb(tmp_path / "a.mat", young + mid)
    _fake_pulsedb(tmp_path / "b.mat", old)
    recs = load_pulsedb(tmp_path, max_subjects=6, max_segments_per_subject=2)
    by_subject = {}
    for r in recs:
        by_subject.setdefault(r.subject_id, []).append(r)
    assert len(by_subject) == 6
    assert all(len(v) == 2 for v in by_subject.values())
    groups = [(v[0].age // 1) for v in by_subject.values()]
    assert sorted(groups) == [25.0, 25.0, 50.0, 50.0, 75.0, 75.0]
    again = load_pulsedb(tmp_path, max_subjects=6, max_segments_per_subject=2)
    assert {r.subject_id for r in again} == set(by_subject)


def test_pulsedb_balancing_when_a_group_runs_out(tmp_path):
    _fake_pulsedb(tmp_path / "a.mat", [("y0", 20.0, 1), ("o0", 80.0, 1), ("o1", 80.0, 1),
                                       ("o2", 80.0, 1)])
    recs = load_pulsedb(tmp_path, max_subjects=3)
    assert len({r.subject_id for r in recs}) == 3
    assert "pulsedb_y0" in {r.subject_id for r in recs}


@pytest.mark.parametrize("loader", [load_bidmc, load_capnobase, load_pulsedb])
def test_missing_data_raises(loader, tmp_path):
    with pytest.raises(FileNotFoundError):
        loader(tmp_path)
    with pytest.raises(FileNotFoundError):
        loader(tmp_path / "does_not_exist")


def _write_pulsedb(path, subject, ages, n_sig):
    with h5py.File(path, "w") as f:
        g = f.create_group("Subset")
        g["Signals"] = np.zeros((n_sig, 3, 1250))
        g["Subject"] = subject
        g["Age"] = np.asarray(ages, dtype=float)


def test_pulsedb_length_mismatch_raises(tmp_path):
    _write_pulsedb(tmp_path / "a.mat", np.array(["a", "b", "c"], dtype="S4"), [1, 2, 3], 2)
    with pytest.raises(ValueError, match=r"a\.mat.*3 subject ids, 3 ages, 2 signal"):
        load_pulsedb(tmp_path)


@pytest.mark.parametrize("subject", [
    np.array([b"p1", b"p1", b"p2"]),
    np.array([7, 7, 8]),
    np.array([[7.0], [7.0], [8.0]]),
    np.array([[b"p1", b"p1", b"p2"]]),
])
def test_pulsedb_supported_subject_layouts(tmp_path, subject):
    _write_pulsedb(tmp_path / "a.mat", subject, [30, 30, 70], 3)
    recs = load_pulsedb(tmp_path)
    assert len(recs) == 3
    assert len({r.subject_id for r in recs}) == 2


def _write_matlab_cellstr_pulsedb(path, ids, ages, transposed=True):
    """Mimic the real VitalDB subset file: Subject is a (1, N) array of object references
    into '#refs#', each pointing at the ID's characters as uint16 (len, 1); Signals is
    (1250, 3, N); Age is (1, N)."""
    with h5py.File(path, "w") as f:
        refs_grp = f.create_group("#refs#")
        refs = []
        for k, sid in enumerate(ids):
            d = refs_grp.create_dataset(f"r{k}", data=np.array([[ord(c)] for c in sid], dtype=np.uint16))
            refs.append(d.ref)
        g = f.create_group("Subset")
        sub = g.create_dataset("Subject", (1, len(ids)), dtype=h5py.ref_dtype)
        sub[0, :] = refs
        n = len(ids)
        sigs = np.random.default_rng(0).normal(size=(n, 3, 1250))
        g["Signals"] = sigs.transpose(2, 1, 0) if transposed else sigs
        g["Age"] = np.asarray(ages, dtype=float).reshape(1, -1)
    return sigs


def test_pulsedb_matlab_cellstr_subjects(tmp_path):
    ids = ["p001234_1", "p001234_1", "p009999_2"]
    sigs = _write_matlab_cellstr_pulsedb(tmp_path / "VitalDB_AAMI_Test_Subset.mat", ids, [64, 64, 31])
    recs = load_pulsedb(tmp_path)
    assert sorted(r.subject_id for r in recs) == ["pulsedb_p001234_1", "pulsedb_p001234_1",
                                                  "pulsedb_p009999_2"]
    by_age = {r.age for r in recs}
    assert by_age == {64.0, 31.0}
    first = next(r for r in recs if r.subject_id == "pulsedb_p009999_2")
    np.testing.assert_allclose(first.ecg, sigs[2, 0])
    np.testing.assert_allclose(first.ppg, sigs[2, 1])


def test_pulsedb_unrecognised_subject_layout_raises(tmp_path):
    _write_pulsedb(tmp_path / "a.mat", np.zeros((5, 3), dtype=np.uint16), [1, 2, 3], 3)
    with pytest.raises(ValueError, match="unrecognised PulseDB Subject layout"):
        load_pulsedb(tmp_path)


def test_pulsedb_missing_group_raises(tmp_path):
    with h5py.File(tmp_path / "a.mat", "w") as f:
        f["Other"] = np.zeros(3)
    with pytest.raises(KeyError, match=r"a\.mat.*Subset"):
        load_pulsedb(tmp_path)


def test_pulsedb_keeps_first_segments_in_file_order(tmp_path):
    sigs = _fake_pulsedb(tmp_path / "a.mat", [("p1", 30.0, 5)])
    recs = load_pulsedb(tmp_path, max_segments_per_subject=2)
    assert len(recs) == 2
    for i, r in enumerate(recs):
        assert np.allclose(r.ecg, sigs[i, 0])


def test_pulsedb_age_group_boundaries():
    from ppg2ecg.loaders.pulsedb import _age_group
    assert [_age_group(a) for a in (39.9, 40.0, 64.9, 65.0)] == [0, 1, 1, 2]
    assert _age_group(float("nan")) == 1


def test_pulsedb_nan_age_loads(tmp_path):
    _fake_pulsedb(tmp_path / "a.mat", [("p1", float("nan"), 2)])
    recs = load_pulsedb(tmp_path)
    assert len(recs) == 2 and np.isnan(recs[0].age)


def test_bidmc_missing_channel_raises(tmp_path):
    wfdb.wrsamp("bidmc01", fs=125, units=["pm", "mV"], sig_name=["RESP", "II"],
                p_signal=np.zeros((100, 2)), write_dir=str(tmp_path), fmt=["16"] * 2)
    with pytest.raises(ValueError, match=r"PLETH.*RESP.*II"):
        load_bidmc(tmp_path)


def test_pulsedb_reads_each_file_in_one_batched_call(tmp_path, monkeypatch):
    sigs = _fake_pulsedb(tmp_path / "a.mat", [("a", 20.0, 3), ("b", 50.0, 2), ("c", 80.0, 4)])
    calls = []
    real = h5py.Dataset.__getitem__

    def spy(self, key):
        if self.name.endswith("/Signals"):
            calls.append(key)
        return real(self, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", spy)
    recs = load_pulsedb(tmp_path, max_segments_per_subject=2)
    assert len(calls) == 1
    got = {(r.subject_id, r.ecg.tobytes()) for r in recs}
    rows = {"a": [0, 1], "b": [3, 4], "c": [5, 6]}
    want = {(f"pulsedb_{s}", sigs[i, 0].tobytes()) for s, idx in rows.items() for i in idx}
    assert got == want
    for r in recs:
        i = next(i for i in range(len(sigs)) if np.array_equal(sigs[i, 0], r.ecg))
        np.testing.assert_array_equal(r.ppg, sigs[i, 1])
