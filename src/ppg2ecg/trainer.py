"""CycleGAN trainer: optimisation step, training loop, checkpoint/resume, time budget."""
from __future__ import annotations

import csv
import itertools
import math
import os
import random
import shutil
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ppg2ecg.config import FS, ExperimentConfig
from ppg2ecg.data import PairedWindows, UnpairedWindows, concat_windowsets
from ppg2ecg.losses import LossWeights, l1, lsgan_d_loss, lsgan_g_loss
from ppg2ecg.metrics import hr_mae, hr_series
from ppg2ecg.models.discriminators import FreqDiscriminator, TimeDiscriminator
from ppg2ecg.models.generator import AttentionUNet1d
from ppg2ecg.windows import WindowSet

NETS = ("G_E", "G_P", "D_tE", "D_tP", "D_fE", "D_fP")
LOSS_KEYS = ["g_total", "d_total", "d_t", "d_f", "adv_t", "adv_f", "cyc", "paired_l1"]
LOG_FIELDS = ["epoch", *LOSS_KEYS, "val_hr_mae", "failure_rate", "lr", "elapsed_hours"]


def load_sets(names: list[str], windows_dir: Path,
              max_subjects_per_set: int | dict[str, int] | None = None,
              seed: int = 42) -> WindowSet:
    """Load and concatenate `<windows_dir>/<name>.npz`.

    A missing or empty set raises: drop unavailable sets from the config instead.
    max_subjects_per_set (N, or {set name: N}) keeps a seeded random choice of N
    subjects from the set's sorted subject list.
    """
    missing = [n for n in names if not (Path(windows_dir) / f"{n}.npz").exists()]
    if missing:
        raise FileNotFoundError(f"window sets {missing} not found in {windows_dir}; "
                                "remove unavailable sets from the config")
    parts = []
    for name in names:
        ws = WindowSet.load(Path(windows_dir) / f"{name}.npz")
        if len(ws.ppg) == 0:
            raise ValueError(f"window set {name} in {windows_dir} has 0 windows")
        n = (max_subjects_per_set.get(name) if isinstance(max_subjects_per_set, dict)
             else max_subjects_per_set)
        subjects = np.unique(ws.subject)  # sorted
        if n is not None and n < len(subjects):
            keep = np.random.default_rng(seed).choice(subjects, size=n, replace=False)
            ws = ws.select(np.isin(ws.subject, keep))
        parts.append(ws)
    return concat_windowsets(parts)


def _lr_factor(epochs: int, decay_start: int):
    """1.0 before decay_start, then linear to 0 at `epochs`."""
    def factor(epoch: int) -> float:
        if epoch < decay_start:
            return 1.0
        return max(0.0, 1.0 - (epoch - decay_start) / max(1, epochs - decay_start))
    return factor


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_copy(src: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _append_log(path: Path, row: dict) -> None:
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def _load_ckpt(path: Path) -> dict:
    # Our checkpoints hold numpy/python RNG states, which weights_only=True rejects.
    # Only load checkpoints produced by this trainer.
    return torch.load(path, map_location="cpu", weights_only=False)


class CycleGANTrainer:
    def __init__(
        self,
        width_mult: float,
        weights: LossWeights,
        use_freq_disc: bool = True,
        lr: float = 1e-4,
        device: str = "cpu",
        amp: bool = False,
    ):
        self.weights = weights
        self.lr = lr  # initial lr; the optimisers' lr decays during fit
        self.device = torch.device(device)
        self.use_amp = bool(amp) and self.device.type == "cuda"
        self.G_E = AttentionUNet1d(width_mult).to(self.device)  # PPG -> ECG
        self.G_P = AttentionUNet1d(width_mult).to(self.device)  # ECG -> PPG
        self.D_tE = TimeDiscriminator(width_mult).to(self.device)
        self.D_tP = TimeDiscriminator(width_mult).to(self.device)
        self.D_fE = FreqDiscriminator(width_mult).to(self.device) if use_freq_disc else None
        self.D_fP = FreqDiscriminator(width_mult).to(self.device) if use_freq_disc else None
        self.discriminators = [d for d in (self.D_tE, self.D_tP, self.D_fE, self.D_fP) if d is not None]
        betas = (0.5, 0.999)
        self.opt_G = torch.optim.Adam(
            itertools.chain(self.G_E.parameters(), self.G_P.parameters()), lr=lr, betas=betas
        )
        self.opt_D = torch.optim.Adam(
            itertools.chain(*(d.parameters() for d in self.discriminators)), lr=lr, betas=betas
        )
        self.scaler_G = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.scaler_D = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    @classmethod
    def from_config(cls, cfg: ExperimentConfig, device: str = "cpu") -> "CycleGANTrainer":
        """amp is also gated on device inside __init__ (CUDA only)."""
        return cls(cfg.width_mult, cfg.loss, cfg.use_freq_disc, cfg.lr, device, amp=cfg.amp)

    def _autocast(self):
        return torch.autocast(device_type=self.device.type, enabled=self.use_amp)

    def _set_d_grad(self, flag: bool) -> None:
        for d in self.discriminators:
            for p in d.parameters():
                p.requires_grad_(flag)

    def train_step(self, ppg: torch.Tensor, ecg: torch.Tensor, paired: bool) -> dict[str, float]:
        w = self.weights
        ppg, ecg = ppg.to(self.device), ecg.to(self.device)
        use_f = self.D_fE is not None
        zero = torch.zeros((), device=self.device)

        # ---- generator update (discriminators frozen) ----
        self._set_d_grad(False)
        try:
            self.opt_G.zero_grad(set_to_none=True)
            with self._autocast():
                fake_ecg = self.G_E(ppg)
                fake_ppg = self.G_P(ecg)
                adv_t = lsgan_g_loss(self.D_tE(fake_ecg)) + lsgan_g_loss(self.D_tP(fake_ppg))
                adv_f = (
                    lsgan_g_loss(self.D_fE(fake_ecg)) + lsgan_g_loss(self.D_fP(fake_ppg)) if use_f else zero
                )
                cyc = l1(self.G_P(fake_ecg), ppg) + l1(self.G_E(fake_ppg), ecg)
                paired_l1 = l1(fake_ecg, ecg) if (paired and w.paired > 0) else zero
                g_total = w.alpha * adv_t + w.beta * adv_f + w.lam * cyc + w.paired * paired_l1
            self.scaler_G.scale(g_total).backward()
            self.scaler_G.step(self.opt_G)
            self.scaler_G.update()
        finally:
            self._set_d_grad(True)

        # ---- discriminator update (on detached fakes) ----
        fake_ecg, fake_ppg = fake_ecg.detach(), fake_ppg.detach()
        self.opt_D.zero_grad(set_to_none=True)
        with self._autocast():
            d_t = (
                lsgan_d_loss(self.D_tE(ecg), self.D_tE(fake_ecg))
                + lsgan_d_loss(self.D_tP(ppg), self.D_tP(fake_ppg))
            )
            d_f = (
                lsgan_d_loss(self.D_fE(ecg), self.D_fE(fake_ecg))
                + lsgan_d_loss(self.D_fP(ppg), self.D_fP(fake_ppg))
                if use_f
                else zero
            )
            d_total = d_t + d_f
        self.scaler_D.scale(d_total).backward()
        self.scaler_D.step(self.opt_D)
        self.scaler_D.update()

        return {
            "g_total": g_total.item(),
            "d_total": d_total.item(),
            "d_t": d_t.item(),
            "d_f": d_f.item(),
            "adv_t": adv_t.item(),
            "adv_f": adv_f.item(),
            "cyc": cyc.item(),
            "paired_l1": paired_l1.item(),
        }

    # ------------------------------------------------------------------ checkpoints
    def _nets(self) -> dict[str, torch.nn.Module]:
        return {n: getattr(self, n) for n in NETS if getattr(self, n) is not None}

    def save(self, path: Path, epoch: int, elapsed_hours: float, best_val: float,
             cfg: ExperimentConfig, since_best: int = 0) -> None:
        """Atomically write the full training state. `epoch` = number of completed epochs;
        `since_best` = epochs since val_hr_mae last improved (for patience).
        Needs the schedulers that `fit` creates."""
        state = {n: m.state_dict() for n, m in self._nets().items()}
        state.update(
            opt_G=self.opt_G.state_dict(), opt_D=self.opt_D.state_dict(),
            sched_G=self.sched_G.state_dict(), sched_D=self.sched_D.state_dict(),
            scaler_G=self.scaler_G.state_dict(), scaler_D=self.scaler_D.state_dict(),
            epoch=epoch, elapsed_hours=elapsed_hours, best_val=best_val, config=cfg.to_dict(),
            since_best=since_best,
            rng_torch=torch.get_rng_state(), rng_numpy=np.random.get_state(),
            rng_python=random.getstate(),
            rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        )
        _atomic_save(state, Path(path))

    def load(self, path: Path) -> dict:
        """Restore everything `save` wrote; return {epoch, elapsed_hours, best_val,
        config, since_best}."""
        state = _load_ckpt(Path(path))
        for n, m in self._nets().items():
            m.load_state_dict(state[n])
        self.opt_G.load_state_dict(state["opt_G"])
        self.opt_D.load_state_dict(state["opt_D"])
        self.sched_G.load_state_dict(state["sched_G"])
        self.sched_D.load_state_dict(state["sched_D"])
        self.scaler_G.load_state_dict(state["scaler_G"])
        self.scaler_D.load_state_dict(state["scaler_D"])
        torch.set_rng_state(state["rng_torch"])
        np.random.set_state(state["rng_numpy"])
        random.setstate(state["rng_python"])
        if state["rng_cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["rng_cuda"])
        meta = {k: state[k] for k in ("epoch", "elapsed_hours", "best_val", "config")}
        meta["since_best"] = state.get("since_best", 0)
        return meta

    def load_weights(self, path: Path) -> None:
        """Load network weights only (fine-tuning). Both generators are required;
        discriminators missing on either side are skipped."""
        state = _load_ckpt(Path(path))
        missing = [n for n in ("G_E", "G_P") if n not in state]
        if missing:
            raise KeyError(f"{path} holds no {missing} weights; cannot initialise from it")
        for n, m in self._nets().items():
            if n in state:
                m.load_state_dict(state[n])

    # ------------------------------------------------------------------ validation
    @staticmethod
    def _time_ordered(ws: WindowSet) -> WindowSet:
        return ws.select(np.lexsort((ws.start_s, ws.record_idx)))

    @staticmethod
    def _ref_hr(ws: WindowSet) -> np.ndarray:
        """HR of the real ECG of `ws` in (record, time) order (constant across epochs)."""
        return hr_series(list(CycleGANTrainer._time_ordered(ws).ecg), "ecg", FS)

    @torch.no_grad()
    def validate(self, ws: WindowSet, batch_size: int, ref_hr: np.ndarray | None = None) -> dict:
        """HR MAE of generated vs real ECG over `ws`, windows sorted into (record, time) order.

        `ref_hr` (from `_ref_hr(ws)`) may be passed to skip recomputing the real-ECG HR.
        """
        if len(ws.ppg) == 0:
            return {"mae": float("nan"), "failure_rate": float("nan"), "n": 0}
        ws = self._time_ordered(ws)
        ppg, subject = ws.ppg, ws.subject
        if ref_hr is None:
            ref_hr = hr_series(list(ws.ecg), "ecg", FS)
        self.G_E.eval()
        try:
            gen = []
            for i in range(0, len(ppg), batch_size):
                x = torch.from_numpy(ppg[i:i + batch_size]).float().unsqueeze(1).to(self.device)
                with self._autocast():
                    y = self.G_E(x)
                gen.append(y.float().squeeze(1).cpu().numpy())
        finally:
            self.G_E.train()
        gen = np.concatenate(gen)
        return hr_mae(hr_series(list(gen), "ecg", FS), ref_hr, subject)

    # ------------------------------------------------------------------ training loop
    def fit(
        self,
        cfg: ExperimentConfig,
        windows_dir: Path,
        ckpt_dir: Path,
        resume: bool,
        max_epochs_this_run: int | None = None,
        on_epoch_end: Callable[[Path], None] | None = None,
    ) -> Path:
        """Train per `cfg`, checkpointing every epoch; return the path of best.pt.

        best.pt = lowest finite validation HR MAE of generated ECG. Stops once the
        accumulated elapsed hours reach cfg.max_hours, after cfg.patience epochs without
        a better val_hr_mae, or after max_epochs_this_run epochs in this call (a
        simulated dying session). Raises RuntimeError (after saving last.pt) if an
        epoch-mean training loss is not finite. `on_epoch_end(ckpt_dir)` runs after
        each epoch's checkpoint and log are written (e.g. to mirror them off-machine).
        """
        ckpt_dir = Path(ckpt_dir)
        last_p, best_p, log_p = ckpt_dir / "last.pt", ckpt_dir / "best.pt", ckpt_dir / "log.csv"
        if last_p.exists() and not resume:
            raise FileExistsError(f"{last_p} exists; pass resume=True or use a new ckpt dir")
        mismatched = [name for name, mine, theirs in (
            ("loss", self.weights, cfg.loss),
            ("use_freq_disc", self.D_fE is not None, cfg.use_freq_disc),
            ("lr", self.lr, cfg.lr),
        ) if mine != theirs]
        if mismatched:
            raise ValueError(f"trainer differs from cfg in {mismatched}; build it with from_config")

        train_ws = load_sets(cfg.train_sets, windows_dir, cfg.max_subjects_per_set, cfg.seed)
        val_ws = load_sets(cfg.val_sets, windows_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Build schedulers on the fresh optimisers BEFORE loading their states.
        factor = _lr_factor(cfg.epochs, cfg.decay_start_epoch)
        self.sched_G = torch.optim.lr_scheduler.LambdaLR(self.opt_G, factor)
        self.sched_D = torch.optim.lr_scheduler.LambdaLR(self.opt_D, factor)

        epoch, elapsed0, best_val, since_best = 0, 0.0, math.inf, 0
        if resume and last_p.exists():
            meta = self.load(last_p)
            epoch, elapsed0, best_val = meta["epoch"], meta["elapsed_hours"], meta["best_val"]
            since_best = meta["since_best"]
            now = cfg.to_dict()
            changed = sorted(k for k in now.keys() | meta["config"].keys()
                             if k != "max_hours" and now.get(k) != meta["config"].get(k))
            if changed:
                warnings.warn(f"resuming with a config that differs from the checkpoint's in "
                              f"{changed}", stacklevel=2)
            print(f"[{cfg.name}] resumed from {last_p} after epoch {epoch}", flush=True)
        elif cfg.init_from:
            self.load_weights(Path(cfg.init_from))
            print(f"[{cfg.name}] initialised weights from {cfg.init_from}", flush=True)

        if cfg.paired:
            ds = PairedWindows(train_ws, cfg.augment_p, seed=cfg.seed)
        else:
            ds = UnpairedWindows(train_ws, train_ws, cfg.augment_p, seed=cfg.seed)
        shuffle_gen = torch.Generator()
        loader = DataLoader(
            ds, batch_size=cfg.batch_size, shuffle=True, generator=shuffle_gen,
            drop_last=len(ds) >= cfg.batch_size, num_workers=cfg.num_workers,
            persistent_workers=False,  # workers must be re-created to see set_epoch
            pin_memory=self.device.type == "cuda",
        )

        t0 = time.monotonic()
        elapsed, ran = elapsed0, 0
        ref_hr = None  # real-ECG val HR, computed once on the first epoch of this call
        stopped_early = cfg.patience is not None and since_best >= cfg.patience
        while epoch < cfg.epochs and elapsed < cfg.max_hours and not stopped_early:
            if max_epochs_this_run is not None and ran >= max_epochs_this_run:
                break
            ds.set_epoch(epoch)
            shuffle_gen.manual_seed(cfg.seed + epoch)  # order depends only on (seed, epoch)
            lr = self.opt_G.param_groups[0]["lr"]
            sums = dict.fromkeys(LOSS_KEYS, 0.0)
            steps = 0
            for ppg, ecg in loader:
                out = self.train_step(ppg, ecg, paired=cfg.paired)
                for k in LOSS_KEYS:
                    sums[k] += out[k]
                steps += 1
            self.sched_G.step()
            self.sched_D.step()
            epoch += 1
            ran += 1
            row = {k: sums[k] / max(steps, 1) for k in LOSS_KEYS}
            diverged = sorted(k for k in LOSS_KEYS if not math.isfinite(row[k]))

            if diverged:  # no validation: a diverged generator's val MAE means nothing
                val = {"mae": math.nan, "failure_rate": math.nan}
                improved = False
            else:
                if ref_hr is None:
                    ref_hr = self._ref_hr(val_ws)
                val = self.validate(val_ws, cfg.batch_size, ref_hr)
                improved = math.isfinite(val["mae"]) and val["mae"] < best_val
            if improved:
                best_val, since_best = val["mae"], 0
            else:
                since_best += 1
            elapsed = elapsed0 + (time.monotonic() - t0) / 3600
            if improved:  # best first: last.pt never records a best that wasn't saved
                self.save(best_p, epoch, elapsed, best_val, cfg, since_best)
            self.save(last_p, epoch, elapsed, best_val, cfg, since_best)
            row.update(epoch=epoch, val_hr_mae=val["mae"], failure_rate=val["failure_rate"],
                       lr=lr, elapsed_hours=elapsed)
            _append_log(log_p, row)
            if on_epoch_end is not None:
                on_epoch_end(ckpt_dir)
            if diverged:
                raise RuntimeError(f"[{cfg.name}] training diverged in epoch {epoch}: epoch-mean "
                                   f"{diverged} not finite ({ {k: row[k] for k in diverged} }); "
                                   f"saved {last_p}, best.pt is untouched")
            print(f"[{cfg.name}] epoch {epoch}/{cfg.epochs} g={row['g_total']:.4f} "
                  f"d={row['d_total']:.4f} val_hr_mae={val['mae']:.3f} "
                  f"fail={val['failure_rate']:.3f} elapsed={elapsed:.3f}h"
                  f"{' (best)' if improved else ''}", flush=True)
            if cfg.patience is not None and since_best >= cfg.patience:
                stopped_early = True

        if stopped_early:
            print(f"[{cfg.name}] early stop: val_hr_mae not improved for {cfg.patience} "
                  f"epochs (stopped after epoch {epoch})", flush=True)

        if epoch < cfg.epochs and elapsed >= cfg.max_hours:
            print(f"[{cfg.name}] time budget of {cfg.max_hours} h reached after epoch {epoch}",
                  flush=True)
        if not last_p.exists():  # no epoch ran in this call on a fresh start
            self.save(last_p, epoch, elapsed, best_val, cfg, since_best)
        if not best_p.exists():
            warnings.warn("no epoch produced a finite val_hr_mae; saving best.pt = last.pt",
                          stacklevel=2)
            _atomic_copy(last_p, best_p)
        return best_p
