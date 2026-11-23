"""Turn Records into aligned, normalised 4 s PPG/ECG windows with metadata."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

from .align import apply_lag, estimate_lag
from .config import FS, WIN
from .quality import CLIP_FRAC, rail_mask, window_ok
from .records import Record
from .signals import bandpass_ecg, bandpass_ppg, minmax_window, resample, segment

MIN_SAMPLES = 800  # bandpass_ecg's filtfilt needs > 771 samples
QualityReport = dict[str, Counter]

_EMPTY_SPEC = {
    "ppg": (np.float32, (0, WIN)), "ecg": (np.float32, (0, WIN)),
    "subject": ("U1", (0,)), "dataset": ("U1", (0,)), "domain": ("U1", (0,)),
    "start_s": (float, (0,)), "record_idx": (int, (0,)), "age": (float, (0,)),
    "motion": (float, (0,)), "activity": ("U1", (0,)),
}


@dataclass
class WindowSet:
    ppg: np.ndarray  # float32 [N, 512] in [-1, 1]
    ecg: np.ndarray
    subject: np.ndarray  # str [N]
    dataset: np.ndarray
    domain: np.ndarray
    start_s: np.ndarray  # window start (s) within the aligned record
    record_idx: np.ndarray  # int [N]; windows of one record share it
    age: np.ndarray  # NaN if unknown
    motion: np.ndarray  # NaN if no ACC
    activity: np.ndarray  # "unknown" if none

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, path: str | Path) -> "WindowSet":
        with np.load(path, allow_pickle=False) as z:
            return cls(**{f.name: z[f.name] for f in fields(cls)})

    def select(self, mask: np.ndarray) -> "WindowSet":
        return WindowSet(**{f.name: getattr(self, f.name)[mask] for f in fields(self)})

    @classmethod
    def concat(cls, parts: list["WindowSet"], rebase: bool = True) -> "WindowSet":
        """Concatenate sets. With rebase, each set's record_idx is offset by the running
        max + 1 so indices stay unique (each set normally starts at 0)."""
        parts = [p for p in parts if len(p.ppg)]
        if rebase:
            shifted, offset = [], 0
            for p in parts:
                q = WindowSet(**{f.name: getattr(p, f.name) for f in fields(p)})
                q.record_idx = p.record_idx + offset
                offset = int(q.record_idx.max()) + 1
                shifted.append(q)
            parts = shifted
        kw = {}
        for name, (dt, shape) in _EMPTY_SPEC.items():
            arrs = [getattr(p, name) for p in parts]
            kw[name] = np.concatenate(arrs) if arrs else np.empty(shape, dtype=dt)
        return cls(**kw)


def _fill_nan(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate NaNs (for filtering only); return (filled, nan_mask)."""
    x = np.asarray(x, dtype=float)
    mask = ~np.isfinite(x)
    if mask.any() and not mask.all():
        idx = np.arange(len(x))
        x = x.copy()
        x[mask] = np.interp(idx[mask], idx[~mask], x[~mask])
    return x, mask


def _resample_mask(mask: np.ndarray, fs_in: float, n_out: int) -> np.ndarray:
    """Nearest-neighbour resample of a boolean mask onto the 128 Hz grid."""
    src = np.clip(np.round(np.arange(n_out) * fs_in / FS).astype(int), 0, len(mask) - 1)
    return mask[src]


@dataclass
class _Prepared:
    rec: Record
    idx: int
    ppg: np.ndarray  # filtered + aligned, not yet normalised
    ecg: np.ndarray
    bad: np.ndarray  # bool, originally-NaN samples (aligned grid)
    rail: np.ndarray  # bool, raw PPG at the record's max/min (aligned grid)
    lag_k: int  # applied lag in samples


def _prepare(rec: Record, idx: int) -> tuple[_Prepared | None, str]:
    """Resample, filter and align one record; (None, reason) if unusable."""
    p, pm = _fill_nan(rec.ppg)
    e, em = _fill_nan(rec.ecg)
    if pm.all() or em.all():
        return None, "all_nan"
    # Clipping: raw samples at the record's rail. Resampling rings around a plateau, so
    # the mask is taken on the raw grid and carried over like the NaN mask.
    rail = rail_mask(np.where(pm, np.nan, p))
    p, e = resample(p, rec.fs_ppg), resample(e, rec.fs_ecg)
    pm = _resample_mask(pm, rec.fs_ppg, len(p))
    rail = _resample_mask(rail, rec.fs_ppg, len(p))
    em = _resample_mask(em, rec.fs_ecg, len(e))
    n = min(len(p), len(e))
    if n < MIN_SAMPLES:
        return None, "too_short"
    p, e, pm, em, rail = p[:n], e[:n], pm[:n], em[:n], rail[:n]
    p, e = bandpass_ppg(p, FS), bandpass_ecg(e, FS)
    lag_s = estimate_lag(p, e, FS)
    k = int(round(lag_s * FS))
    p, e = apply_lag(p, e, lag_s, FS)
    pm, em = apply_lag(pm, em, lag_s, FS)
    rail, _ = apply_lag(rail, em, lag_s, FS)
    if len(p) < WIN:
        return None, "too_short"
    return _Prepared(rec, idx, p, e, pm | em, rail, k), "ok"


def _subject_stats(prs: list[_Prepared]) -> tuple[float, float, float, float]:
    """Pooled (ppg mean, ppg std, ecg mean, ecg std) over a subject's valid samples."""
    pv = np.concatenate([q.ppg[~q.bad] for q in prs])
    ev = np.concatenate([q.ecg[~q.bad] for q in prs])
    pm, ps = (pv.mean(), pv.std()) if len(pv) else (0.0, 1.0)
    em, es = (ev.mean(), ev.std()) if len(ev) else (0.0, 1.0)
    return pm, ps or 1.0, em, es or 1.0


def _span_values(arr: np.ndarray, fs: float, t0: float, t1: float) -> np.ndarray:
    a0 = int(round(t0 * fs))
    a1 = max(a0 + 1, int(round(t1 * fs)))
    return arr[a0:min(a1, len(arr))]


@dataclass
class _RecordMeta:
    """Per-record ACC/activity in a form that is cheap to slice per window."""
    acc: np.ndarray | None  # float [n, 3]
    fs_acc: float | None
    act_codes: np.ndarray | None  # int [n], index into act_labels
    act_labels: np.ndarray | None  # str, sorted
    fs_activity: float | None


def _record_meta(rec: Record) -> _RecordMeta:
    """Encode the record's activity labels once (WESAD has ~5M labels per subject)."""
    acc = np.asarray(rec.acc, dtype=float) if rec.acc is not None and rec.fs_acc else None
    codes = labels = None
    if rec.activity is not None and rec.fs_activity:
        raw_codes, uniques = pd.factorize(np.asarray(rec.activity).reshape(-1),
                                          use_na_sentinel=False)
        uniques = np.array([str(u) for u in uniques])
        order = np.argsort(uniques, kind="stable")
        rank = np.empty(len(order), dtype=np.intp)
        rank[order] = np.arange(len(order))
        codes, labels = rank[raw_codes], uniques[order]
    return _RecordMeta(acc, rec.fs_acc, codes, labels, rec.fs_activity)


def _window_meta(meta: _RecordMeta, k: int, start: int) -> tuple[float, str]:
    """(motion, activity) over the window span, in aligned-PPG original time."""
    t0 = (start + k) / FS
    t1 = t0 + WIN / FS
    motion = np.nan
    if meta.acc is not None:
        seg = _span_values(meta.acc, meta.fs_acc, t0, t1)
        if len(seg):
            motion = float(np.std(np.sqrt((seg ** 2).sum(axis=1))))
    activity = "unknown"
    if meta.act_codes is not None:
        seg = _span_values(meta.act_codes, meta.fs_activity, t0, t1)
        if len(seg):
            # labels are sorted and argmax takes the first max: ties -> first label
            activity = str(meta.act_labels[np.argmax(np.bincount(seg))])
    return motion, activity


def build_windows(records: list[Record], overlap: float) -> tuple[WindowSet, QualityReport]:
    report: QualityReport = defaultdict(Counter)
    prepared: list[_Prepared] = []
    for i, rec in enumerate(records):
        prep, reason = _prepare(rec, i)
        if prep is None:
            report[rec.dataset][reason] += 1
        else:
            prepared.append(prep)

    # Pooled per-subject statistics over originally-finite samples.
    by_subject: dict[str, list[_Prepared]] = defaultdict(list)
    for pr in prepared:
        by_subject[pr.rec.subject_id].append(pr)
    stats = {sid: _subject_stats(prs) for sid, prs in by_subject.items()}

    parts: list[WindowSet] = []
    for pr in prepared:
        rec = pr.rec
        pm, ps, em, es = stats[rec.subject_id]
        p = (pr.ppg - pm) / ps
        e = (pr.ecg - em) / es
        p[pr.bad] = np.nan
        e[pr.bad] = np.nan
        pw, starts = segment(p, WIN, overlap)
        ew, _ = segment(e, WIN, overlap)
        rw, _ = segment(pr.rail, WIN, overlap)
        meta = _record_meta(rec)
        rows = {k: [] for k in ("ppg", "ecg", "start_s", "motion", "activity")}
        for pwin, ewin, rwin, s in zip(pw, ew, rw, starts):
            ok, reason = window_ok(pwin, ewin, FS)
            if reason in ("ok", "no_rpeaks") and rwin.mean() > CLIP_FRAC:
                ok, reason = False, "clipped"  # raw PPG saturated (filtering hides it)
            report[rec.dataset][reason] += 1
            if not ok:
                continue
            motion, activity = _window_meta(meta, pr.lag_k, int(s))
            rows["ppg"].append(minmax_window(pwin))
            rows["ecg"].append(minmax_window(ewin))
            rows["start_s"].append(s / FS)
            rows["motion"].append(motion)
            rows["activity"].append(activity)
        n = len(rows["start_s"])
        if n == 0:
            continue
        parts.append(WindowSet(
            ppg=np.asarray(rows["ppg"], dtype=np.float32),
            ecg=np.asarray(rows["ecg"], dtype=np.float32),
            subject=np.full(n, rec.subject_id),
            dataset=np.full(n, rec.dataset),
            domain=np.full(n, rec.domain),
            start_s=np.asarray(rows["start_s"], dtype=float),
            record_idx=np.full(n, pr.idx, dtype=int),
            age=np.full(n, rec.age, dtype=float),
            motion=np.asarray(rows["motion"], dtype=float),
            activity=np.asarray(rows["activity"]),
        ))
    return WindowSet.concat(parts, rebase=False), dict(report)
