"""BIDMC loader (ICU fingertip PPG + lead II ECG, both 125 Hz)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import wfdb

from ppg2ecg.records import Record

PPG_NAME = "PLETH"
ECG_NAME = "II"


def _clean(name: str) -> str:
    return name.strip(" ,")


def _read_age(fix_path: Path) -> float:
    if not fix_path.exists():
        return float("nan")
    m = re.search(r"^\s*Age:\s*(\d+)(\+?)", fix_path.read_text(errors="replace"), re.M)
    return float(m.group(1)) if m else float("nan")


def load_bidmc(root: Path | str) -> list[Record]:
    root = Path(root)
    heas = sorted(p for p in root.glob("bidmc*.hea") if re.fullmatch(r"bidmc\d+", p.stem))
    if not heas:
        raise FileNotFoundError(f"no BIDMC records (bidmcNN.hea) found under {root}")
    records = []
    for hea in heas:
        rec = wfdb.rdrecord(str(hea.with_suffix("")))
        names = [_clean(n) for n in rec.sig_name]
        missing = [n for n in (PPG_NAME, ECG_NAME) if n not in names]
        if missing:
            raise ValueError(f"{hea}: channel(s) {missing} not found; channels present: {names}")
        ppg = rec.p_signal[:, names.index(PPG_NAME)]
        ecg = rec.p_signal[:, names.index(ECG_NAME)]
        num = hea.stem[len("bidmc"):]
        records.append(Record(
            subject_id=f"bidmc_{num}", dataset="bidmc", domain="hospital",
            ppg=np.asarray(ppg, dtype=np.float64), fs_ppg=float(rec.fs),
            ecg=np.asarray(ecg, dtype=np.float64), fs_ecg=float(rec.fs),
            age=_read_age(root / f"{hea.stem}_Fix.txt"),
        ))
    return records
