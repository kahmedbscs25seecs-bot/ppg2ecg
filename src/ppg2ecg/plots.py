"""Evaluation figures (PNG, Agg backend): waveform overlays, spectrogram pair, HR bars."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import spectrogram  # noqa: E402

from ppg2ecg.config import FS  # noqa: E402
from ppg2ecg.metrics import rmse  # noqa: E402
from ppg2ecg.windows import WindowSet  # noqa: E402

REAL_COLOR = "#2a78d6"  # categorical slot 1
GEN_COLOR = "#eb6834"  # categorical slot 2
PPG_COLOR = "#1baf7a"  # categorical slot 3
GRID_COLOR = "#d9d9d6"


def _style(ax) -> None:
    ax.grid(True, color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_overlays(ws: WindowSet, gen_ecg: np.ndarray, out_dir: str | Path) -> list[Path]:
    """Best / median / worst window (by RMSE) per dataset: real vs generated ECG.

    Writes `overlay_<dataset>.png` into out_dir; returns the paths.
    """
    out_dir = Path(out_dir)
    paths = []
    t = np.arange(ws.ecg.shape[1]) / FS
    for ds in np.unique(ws.dataset):
        idx = np.flatnonzero(ws.dataset == ds)
        err = np.array([rmse(ws.ecg[i], gen_ecg[i]) for i in idx])
        order = idx[np.argsort(err, kind="stable")]
        picks = [("best", order[0]), ("median", order[len(order) // 2]), ("worst", order[-1])]
        fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
        for ax, (label, i) in zip(axes, picks):
            ax.plot(t, ws.ecg[i], color=REAL_COLOR, linewidth=1.5, label="real ECG")
            ax.plot(t, gen_ecg[i], color=GEN_COLOR, linewidth=1.5, label="generated ECG")
            ax.set_title(f"{label}: {ws.subject[i]}  RMSE {rmse(ws.ecg[i], gen_ecg[i]):.3f}",
                         fontsize=10, loc="left")
            _style(ax)
        axes[0].legend(loc="upper right", frameon=False, fontsize=9)
        axes[-1].set_xlabel("time (s)")
        fig.suptitle(f"{ds}: real vs generated ECG")
        paths.append(_save(fig, out_dir / f"overlay_{ds}.png"))
    return paths


def plot_spectrograms(real: np.ndarray, gen: np.ndarray, path: str | Path, fs: int = FS) -> Path:
    """Side-by-side spectrograms (dB) of one real and one generated ECG window."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    specs = []
    for x in (real, gen):
        f, tt, S = spectrogram(np.asarray(x, dtype=float), fs=fs, nperseg=64, noverlap=48)
        specs.append(10 * np.log10(S + 1e-12))
    vmin = min(s.min() for s in specs)
    vmax = max(s.max() for s in specs)
    for ax, s, title in zip(axes, specs, ("real ECG", "generated ECG")):
        mesh = ax.pcolormesh(tt, f, s, shading="auto", cmap="Blues", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("time (s)")
    axes[0].set_ylabel("frequency (Hz)")
    fig.colorbar(mesh, ax=axes, label="power (dB)")
    return _save(fig, path)


def plot_hr_bars(hr: pd.DataFrame, path: str | Path) -> Path:
    """HR MAE vs real ECG, generated ECG vs PPG, per window length (all windows)."""
    lengths = sorted(hr["window_s"].unique())
    x = np.arange(len(lengths))
    width = 0.38
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, (method, label, color) in enumerate(
        (("gen_ecg", "generated ECG", GEN_COLOR), ("ppg", "wrist PPG", PPG_COLOR))
    ):
        mae = hr[hr["method"] == method].set_index("window_s").reindex(lengths)["mae"].to_numpy(float)
        pos = x + (k - 0.5) * (width + 0.02)
        ok = np.isfinite(mae)
        ax.bar(pos[ok], mae[ok], width, color=color, label=label)
        for p in pos[~ok]:  # no estimate: never draw a misleading 0 bar
            ax.annotate("n/a", (p, 0), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, color="#5f5e5a")
    ax.set_xticks(x, [f"{s} s" for s in lengths])
    ax.set_xlabel("window length")
    ax.set_ylabel("HR MAE (bpm)")
    ax.set_title("HR MAE vs real chest ECG (all windows)", fontsize=10, loc="left")
    ax.legend(frameon=False)
    _style(ax)
    return _save(fig, path)
