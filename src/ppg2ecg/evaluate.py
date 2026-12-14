"""Evaluation of a PPG->ECG generator: waveform metrics, the HR hard bar and breakdowns.

Fair-comparison rules (binding):
- generated ECG, real ECG and PPG use the SAME segments (`stitch_segments`) at each
  window length (4/8/16 s);
- ECG detector for generated/real ECG, PPG detector for PPG (`metrics.hr_series`);
- the primary number is over ALL test windows; low-motion numbers are secondary and
  always carry their coverage;
- failed HR estimates are imputed by carry-forward for both methods (`metrics.hr_mae`).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ppg2ecg.config import FS, WIN
from ppg2ecg.metrics import frechet, hr_mae, hr_series, prd, rmse
from ppg2ecg.windows import WindowSet

WINDOW_SECONDS = (4, 8, 16)
METHODS = ("gen_ecg", "ppg")
FD_MAX_WINDOWS = 1000
FD_SEED = 42
AGE_BINS = ((-math.inf, 18, "<18"), (18, 40, "18–40"), (40, 65, "40–65"), (65, math.inf, "65+"))
_WIN_S = WIN / FS  # 4.0 s; eval windows have 0 % overlap
_HR_COLS = ["mae", "failure_rate", "n"]


# ---------------------------------------------------------------------- inference
def predict(G_E: nn.Module, ws: WindowSet, batch_size: int = 256, device: str = "cuda") -> np.ndarray:
    """Generated ECG [N, 512] (float32) for every PPG window of `ws`."""
    if len(ws.ppg) == 0:
        return np.empty((0, WIN), dtype=np.float32)
    G_E = G_E.to(device)
    was_training = G_E.training
    G_E.eval()
    out = []
    try:
        with torch.no_grad():
            for i in range(0, len(ws.ppg), batch_size):
                x = torch.from_numpy(np.asarray(ws.ppg[i:i + batch_size], dtype=np.float32))
                y = G_E(x.unsqueeze(1).to(device))
                out.append(y.float().squeeze(1).cpu().numpy())
    finally:
        G_E.train(was_training)
    return np.concatenate(out)


# ---------------------------------------------------------------------- segments
def _segment_windows(ws: WindowSet, seconds: int) -> list[np.ndarray]:
    """Window indices of each segment, in (record_idx, start_s) order."""
    if seconds <= 0 or seconds % _WIN_S:
        raise ValueError(f"seconds must be a positive multiple of {_WIN_S:g}, got {seconds}")
    k = int(seconds // _WIN_S)
    order = np.lexsort((ws.start_s, ws.record_idx))
    segments: list[np.ndarray] = []
    run: list[int] = []

    def flush() -> None:
        for j in range(0, len(run) - k + 1, k):  # incomplete tail dropped
            segments.append(np.array(run[j:j + k]))

    for i in order:
        if run and not (ws.record_idx[i] == ws.record_idx[run[-1]]
                        and abs(ws.start_s[i] - ws.start_s[run[-1]] - _WIN_S) <= 1e-6):
            flush()
            run = []
        run.append(int(i))
    flush()
    return segments


def stitch_segments(
    ws: WindowSet, signals: np.ndarray, seconds: int
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Concatenate contiguous windows into `seconds`-long segments (incomplete tails dropped).

    Returns (segments, subject per segment, index of each segment's first window), in
    (record_idx, start_s) order, which is the time order `metrics.hr_mae` needs.
    """
    idx = _segment_windows(ws, seconds)
    first = np.array([s[0] for s in idx], dtype=int)
    return _stitch(signals, idx), ws.subject[first], first


def _stitch(signals: np.ndarray, idx: list[np.ndarray]) -> list[np.ndarray]:
    """One flat segment per window-index array."""
    return [np.concatenate([signals[i] for i in s]) for s in idx]


# ---------------------------------------------------------------------- motion
def choose_motion_threshold(ws_wrist_train: WindowSet, forbid_subjects: set[str] | None = None) -> float:
    """90th percentile of motion over DaLiA "sitting" windows of wrist-TRAIN."""
    overlap = set(ws_wrist_train.subject) & set(forbid_subjects or ())
    if overlap:
        raise ValueError(f"motion threshold must come from training subjects; got {sorted(overlap)}")
    m = ws_wrist_train.motion[(ws_wrist_train.dataset == "dalia")
                              & (ws_wrist_train.activity == "sitting")]
    m = m[np.isfinite(m)]
    if len(m) == 0:
        raise ValueError("no DaLiA 'sitting' windows with finite motion to set the threshold")
    return float(np.percentile(m, 90))


def age_group(age: float) -> str | None:
    """Left-closed age bin label; None for NaN."""
    if not np.isfinite(age):
        return None
    for lo, hi, label in AGE_BINS:
        if lo <= age < hi:
            return label
    return None


# ---------------------------------------------------------------------- results
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


@dataclass
class Results:
    waveform: pd.DataFrame
    hr: pd.DataFrame  # PRIMARY: all test windows
    hr_per_subject: pd.DataFrame
    by_activity: pd.DataFrame
    by_age_group: pd.DataFrame
    low_motion: pd.DataFrame  # secondary; always read with coverage_pct
    verdict: dict[int, bool]  # window length (s) -> gen_ecg mae < ppg mae, all windows
    low_motion_threshold: float | None = None
    notes: list[str] = field(default_factory=list)
    datasets: dict[str, dict[str, int]] = field(default_factory=dict)  # n_subjects, n_windows
    quality_filter: dict | None = None  # per evaluated set: kept / dropped-by-reason counts

    TABLES = ("waveform", "hr", "hr_per_subject", "by_activity", "by_age_group", "low_motion")

    def to_dir(self, out: str | Path) -> None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        for name in self.TABLES:
            getattr(self, name).to_csv(out / f"{name}.csv", index=False)
        summary = {
            "verdict": self.verdict,
            "hr": self.hr.to_dict("records"),
            "low_motion": self.low_motion.to_dict("records"),
            "low_motion_threshold": self.low_motion_threshold,
            "datasets": self.datasets,
            "quality_filter": self.quality_filter,
            "notes": self.notes,
        }
        with open(out / "summary.json", "w", encoding="utf-8") as f:
            json.dump(_jsonable(summary), f, indent=2, allow_nan=False)


# ---------------------------------------------------------------------- evaluation
def _waveform_table(ws: WindowSet, gen_ecg: np.ndarray) -> pd.DataFrame:
    n = len(ws.ecg)
    df = pd.DataFrame({
        "dataset": ws.dataset, "subject": ws.subject,
        "rmse": [rmse(a, b) for a, b in zip(ws.ecg, gen_ecg)],
        "prd": [prd(a, b) for a, b in zip(ws.ecg, gen_ecg)],
        "fd": np.nan,
    })
    rng = np.random.default_rng(FD_SEED)
    sample = rng.choice(n, size=min(FD_MAX_WINDOWS, n), replace=False)
    df.loc[sample, "fd"] = [frechet(ws.ecg[i], gen_ecg[i]) for i in sample]

    def agg(scope: str, group: str, d: pd.DataFrame) -> dict:
        return {"scope": scope, "group": group, "rmse": d["rmse"].mean(), "prd": d["prd"].mean(),
                "fd": d["fd"].mean(), "n": len(d), "n_fd": int(d["fd"].notna().sum())}

    rows = [agg("overall", "all", df)]
    rows += [agg("dataset", g, d) for g, d in df.groupby("dataset", sort=True)]
    rows += [agg("subject", g, d) for g, d in df.groupby("subject", sort=True)]
    return pd.DataFrame(rows)


def _hr_rows(key: dict, hr: dict[str, np.ndarray], ref: np.ndarray, groups: np.ndarray,
             mask: np.ndarray) -> list[dict]:
    return [{**key, "method": m, **hr_mae(hr[m][mask], ref[mask], groups[mask])} for m in METHODS]


def ensemble_hr(hrs: list[np.ndarray]) -> np.ndarray:
    """Per-segment median of several HR series, ignoring failed (NaN) estimates.

    A segment fails (NaN) only when every member failed on it.
    """
    stack = np.vstack([np.asarray(h, dtype=float) for h in hrs])
    out = np.full(stack.shape[1], np.nan)
    ok = ~np.all(np.isnan(stack), axis=0)
    out[ok] = np.nanmedian(stack[:, ok], axis=0)
    return out


def evaluate(ws: WindowSet, gen_ecg: np.ndarray, low_motion_threshold: float | None,
             extra_gen_ecgs: list[np.ndarray] | None = None) -> Results:
    """Evaluate one generator's ECG, or an ensemble when `extra_gen_ecgs` is given.

    Ensemble: the generated-ECG HR of each segment is the median of the members' HRs
    (`ensemble_hr`); waveform metrics and plots stay those of `gen_ecg` (the first member).
    """
    gen_ecg = np.asarray(gen_ecg)
    members = [gen_ecg] + [np.asarray(g) for g in (extra_gen_ecgs or [])]
    for g in members:
        if g.shape != ws.ecg.shape:
            raise ValueError(f"gen_ecg shape {g.shape} != ecg shape {ws.ecg.shape}")
    hr_rows, subj_rows, act_rows, age_rows, low_rows = [], [], [], [], []
    verdict: dict[int, bool] = {}
    notes = []
    if low_motion_threshold is None:
        notes.append("no motion threshold given: low-motion table is empty")
    if len(members) > 1:
        notes.append(f"ensemble of {len(members)} generators: gen_ecg HR = median of member HRs per "
                     f"segment; waveform metrics are the first member's")

    for s in WINDOW_SECONDS:
        # one segment index per length: all three signals are sliced from it
        idx = _segment_windows(ws, s)
        first = np.array([i[0] for i in idx], dtype=int)
        subject = ws.subject[first]
        hr = {
            "gen_ecg": ensemble_hr([hr_series(_stitch(g, idx), "ecg", FS) for g in members]),
            "ppg": hr_series(_stitch(ws.ppg, idx), "ppg", FS),
        }
        ref = hr_series(_stitch(ws.ecg, idx), "ecg", FS)
        everything = np.ones(len(idx), dtype=bool)

        rows = _hr_rows({"window_s": s}, hr, ref, subject, everything)
        hr_rows += rows
        verdict[s] = bool(rows[0]["mae"] < rows[1]["mae"])  # NaN -> False

        for subj in np.unique(subject):
            m = subject == subj
            ds = ws.dataset[first[m][0]]
            subj_rows += _hr_rows({"window_s": s, "subject": subj, "dataset": ds}, hr, ref, subject, m)

        activity = ws.activity[first]
        for act in np.unique(activity):
            if act != "unknown":
                act_rows += _hr_rows({"window_s": s, "activity": act}, hr, ref, subject, activity == act)

        groups = np.array([age_group(a) for a in ws.age[first]], dtype=object)
        for _, _, label in AGE_BINS:
            m = groups == label
            if m.any():
                age_rows += _hr_rows({"window_s": s, "age_group": label}, hr, ref, subject, m)

        if low_motion_threshold is not None:
            low = np.array([np.all(np.isfinite(ws.motion[i]) & (ws.motion[i] < low_motion_threshold))
                            for i in idx], dtype=bool)
            valid = ~np.isnan(ref)
            cov = 100.0 * (low & valid).sum() / valid.sum() if valid.any() else math.nan
            low_rows += [{**r, "coverage_pct": cov, "threshold": low_motion_threshold}
                         for r in _hr_rows({"window_s": s}, hr, ref, subject, low)]

    def frame(rows: list[dict], key: list[str], extra: tuple[str, ...] = ()) -> pd.DataFrame:
        return pd.DataFrame(rows, columns=[*key, "method", *_HR_COLS, *extra])

    return Results(
        waveform=_waveform_table(ws, gen_ecg),
        hr=frame(hr_rows, ["window_s"]),
        hr_per_subject=frame(subj_rows, ["window_s", "subject", "dataset"]),
        by_activity=frame(act_rows, ["window_s", "activity"]),
        by_age_group=frame(age_rows, ["window_s", "age_group"]),
        low_motion=frame(low_rows, ["window_s"], ("coverage_pct", "threshold")),
        verdict=verdict,
        low_motion_threshold=low_motion_threshold,
        notes=notes,
        datasets={str(ds): {"n_subjects": len(np.unique(ws.subject[ws.dataset == ds])),
                            "n_windows": int((ws.dataset == ds).sum())}
                  for ds in np.unique(ws.dataset)},
    )
