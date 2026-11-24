"""CapnoBase loader (8-minute fingertip PPG + ECG, 300 Hz)."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import scipy.io

from ppg2ecg.loaders import flat
from ppg2ecg.records import Record


def _read_v7(path: Path) -> dict:
    m = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    return {
        "ppg": m["signal"].pleth.y, "ecg": m["signal"].ecg.y,
        "fs_ppg": m["param"].samplingrate.pleth, "fs_ecg": m["param"].samplingrate.ecg,
        "age": getattr(getattr(m.get("meta"), "subject", None), "age", None),
    }


def _read_v73(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        age = f["meta/subject/age"][()] if "meta/subject/age" in f else None
        return {
            "ppg": f["signal/pleth/y"][()], "ecg": f["signal/ecg/y"][()],
            "fs_ppg": f["param/samplingrate/pleth"][()],
            "fs_ecg": f["param/samplingrate/ecg"][()],
            "age": age,
        }


def _to_age(x) -> float:
    try:
        return float(np.asarray(x, dtype=np.float64).reshape(-1)[0])
    except (TypeError, ValueError, IndexError):
        return float("nan")


def load_capnobase(root: Path | str) -> list[Record]:
    files = sorted(Path(root).glob("*_8min.mat"))
    if not files:
        raise FileNotFoundError(f"no CapnoBase files (*_8min.mat) found under {root}")
    records = []
    for path in files:
        try:
            d = _read_v7(path)
        except NotImplementedError:  # MATLAB v7.3 = HDF5
            d = _read_v73(path)
        records.append(Record(
            subject_id=f"capno_{path.name.split('_')[0]}", dataset="capno", domain="hospital",
            ppg=flat(d["ppg"]), fs_ppg=float(np.asarray(d["fs_ppg"]).reshape(-1)[0]),
            ecg=flat(d["ecg"]), fs_ecg=float(np.asarray(d["fs_ecg"]).reshape(-1)[0]),
            age=_to_age(d["age"]),
        ))
    return records
