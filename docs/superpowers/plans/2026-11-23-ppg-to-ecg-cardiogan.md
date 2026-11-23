# Wrist PPG → ECG (CardioGAN-style) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, train and evaluate a CardioGAN-style CycleGAN that turns wrist PPG into ECG. Pretrain it on public hospital data, adapt it to wrist data, and show that heart rate from the generated ECG beats heart rate from the wrist PPG on unseen subjects.

**Architecture:** A Python package `ppg2ecg` does the work. Raw datasets → per-dataset loaders → a common `Record` → preprocessing (resample 128 Hz, filter, align, z-score, 4 s windows, quality checks) → `.npz` window files. A PyTorch CycleGAN (attention U-Net generators, time + frequency discriminators) trains on Kaggle/Colab from YAML configs, with checkpoint/resume. An evaluation module produces waveform and heart-rate metrics, breakdowns and plots. Code is unit-tested locally on CPU with synthetic signals. Real data and training live only in the cloud.

**Tech Stack:** Python ≥3.10, PyTorch ≥2.1, NumPy, SciPy, neurokit2, wfdb, h5py, pandas, numba, matplotlib, PyYAML, pytest. Training on Kaggle notebooks (Colab as backup).

**Spec:** `docs/ppg-to-ecg-design.md`

## Global Constraints

- Sampling rate everywhere after preprocessing: **128 Hz**. Window: **512 samples (4 s)**.
- Window overlap: **10% for train subjects**, **0% for validation and test subjects** (so test windows can be stitched end-to-end for longer HR windows).
- ECG band-pass **3–45 Hz (FIR)**; PPG band-pass **1–8 Hz (Butterworth)**; z-score **per subject**; each window min-max scaled to **[-1, 1]**.
- Loss weights: time-adversarial **α = 3**, frequency-adversarial **β = 1**, cycle **λ = 30**; Adam **lr 1e-4**, betas (0.5, 0.999), constant then linear decay to 0.
- Every training run is **≤ 6 GPU-hours** and must checkpoint every epoch and resume after a session dies.
- All splits are **by subject**. Seed **42**. Wrist: DaLiA 10/2/3 + WESAD 10/2/3 (train/val/test) = **20/4/6**. Hospital: **80/10/10** per dataset. **Test subjects are never used for training, tuning, fine-tuning or threshold choice.**
- Raw data, window files and checkpoints are **never committed** to git.
- No code runs on the team's PC except CPU unit tests. No WSL2, Docker or Hyper-V.
- **Hard bar:** on wrist-test, HR MAE from generated ECG < HR MAE from wrist PPG. Both use the same windows and window length, and both use proper detectors. The primary number is over **all** test windows.
- Each person must be able to explain every task they own. Each task has an **Explain it** line, which is part of "done".

## Review Focus

1. **NaN gaps and flat lines in raw hospital signals** (BIDMC and PulseDB have them). Such windows are dropped and counted in the quality log. They never crash preprocessing or put NaN into a loss. Test: `test_window_ok_rejects_nan_and_flat` (Task 2), `test_build_windows_drops_nan_windows` (Task 6).
2. **Peak detector finds < 2 beats in a window** (common for a half-trained generator). That window's HR is a detection failure. It's imputed by carry-forward the same way for both methods, and the failure rate is reported, so failures can't be silently dropped to flatter a method. Test: `test_hr_mae_counts_failures_with_carry_forward` (Task 11).
3. **A Kaggle session dies mid-training.** Resuming continues from the last finished epoch, with the same optimizer and scheduler state, and doesn't restart the LR schedule. Test: `test_resume_continues_epoch_and_lr` (Task 10).
4. **PPG and ECG with different rates and lengths** (DaLiA/WESAD: 64 Hz vs 700 Hz). After resampling, both are cut to the same duration, so window *i* of PPG and of ECG cover the same seconds. Test: `test_build_windows_keeps_ppg_ecg_time_aligned` (Task 6).
5. **WESAD has no DaLiA-style activity labels; hospital data has no accelerometer.** Breakdowns and motion gating treat those windows as `"unknown"` / NaN motion. They're excluded from activity and low-motion tables, without errors. Test: `test_breakdowns_handle_unknown_activity_and_nan_motion` (Task 12).

## Team ownership and schedule

| Week | Person A — data + evaluation | Person B — model + training |
|---|---|---|
| 1 | Tasks 1–6 (pipeline, loaders, splits, windows) | Task 7 (datasets/augment), Task 8 (networks); read the CardioGAN paper |
| 2 | Tasks 11–12 (metrics, evaluate); upload window files (Task 13 step 1) | Tasks 9–10 (training); overfit check; launch E1 (Task 13) |
| 3 | Evaluate E1/E2/E3; breakdowns; lever 1 and 4 (eval-only) | Task 14 (E2, E3, E2-small); Task 15 levers 2, 3, 5 |
| 4 | Task 16 (E4/E5 only if bar met); Task 17 report + slides + rehearsal (both) | same |

Every Friday, each person explains their week's tasks to the other in 10 minutes, without notes. If they can't, the task isn't done.

---

## File structure

```
pyproject.toml                  deps, pytest config, package metadata
.gitignore                      data/, checkpoints/, outputs/, *.npz, *.pt
src/ppg2ecg/
  config.py                     constants (FS, WIN, overlaps, filter bands, loss weights) + YAML ExperimentConfig
  records.py                    Record dataclass (one subject/segment of raw paired signals)
  signals.py                    resample, band-pass filters, z-score, segment, min-max
  peaks.py                      R-peak / PPG-peak detection, HR from peaks
  quality.py                    window_ok() checks
  align.py                      PPG↔ECG pulse-arrival lag estimate + apply
  loaders/dalia.py, wesad.py    wrist datasets → list[Record]
  loaders/bidmc.py, capnobase.py, pulsedb.py   hospital datasets → list[Record]
  splits.py                     by-subject splits, save/load JSON
  windows.py                    Record list → WindowSet (.npz) + QualityReport
  augment.py                    motion-noise augmentation for PPG
  data.py                       torch Datasets: unpaired / paired
  models/generator.py           AttentionUNet1d
  models/discriminators.py      log_stft, TimeDiscriminator, FreqDiscriminator
  losses.py                     LSGAN adversarial, cycle L1, paired L1
  trainer.py                    CycleGANTrainer (one train step, checkpoint/resume, time budget)
  metrics.py                    rmse, prd, frechet, HR series + MAE with failure handling
  evaluate.py                   predict, stitch, HR at 4/8/16 s, breakdowns, tables
  plots.py                      overlays, spectrograms, results bar charts
scripts/
  prepare_data.py               raw → splits.json + window .npz + quality log
  train.py                      python scripts/train.py configs/e1.yaml [--resume]
  evaluate.py                   python scripts/evaluate.py <ckpt> --split val|test --out outputs/<exp>
configs/                        e1.yaml, e2.yaml, e2_small.yaml, e3.yaml, e4.yaml, e5.yaml, levers/*.yaml
splits/splits.json              committed (subject IDs only, no data)
notebooks/kaggle_run.ipynb      thin wrapper: install package, run a script
tests/                          one test file per module + conftest.py synthetic signal helpers
docs/learning/                  one short "explain it" note per task (written by the owner, in their own words)
```

---

### Task 1: Project scaffold and signal preprocessing *(Person A, week 1)*

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/ppg2ecg/__init__.py`, `src/ppg2ecg/config.py`, `src/ppg2ecg/signals.py`
- Test: `tests/conftest.py`, `tests/test_signals.py`

**Interfaces:**
- Produces: `config.FS = 128`, `config.WIN = 512`, `config.TRAIN_OVERLAP = 0.1`, `config.EVAL_OVERLAP = 0.0`, `config.ECG_BAND = (3.0, 45.0)`, `config.PPG_BAND = (1.0, 8.0)`
- Produces: `resample(x: np.ndarray, fs_in: float, fs_out: float = FS) -> np.ndarray`, `bandpass_ecg(x, fs=FS) -> np.ndarray`, `bandpass_ppg(x, fs=FS) -> np.ndarray`, `zscore(x) -> np.ndarray`, `segment(x, win=WIN, overlap: float = 0.0) -> tuple[np.ndarray, np.ndarray]` (windows `[N, win]`, start indices `[N]`), `minmax_window(w: np.ndarray) -> np.ndarray`
- Produces (tests): `conftest.make_paired_signal(hr_bpm: float, lag_s: float, fs: int, duration_s: float) -> tuple[ppg, ecg, r_peak_idx]`. ECG is a sharp spike train (R-peaks) plus a small T-wave bump. PPG is a Gaussian pulse at each R-peak + `lag_s`.

- [ ] **Step 1: Initialise the repo.** `git init`. Create `.gitignore` with `data/ checkpoints/ outputs/ *.npz *.pt *.pkl *.mat .venv/`. Create `pyproject.toml` (src layout, deps from Tech Stack, `[tool.pytest.ini_options] testpaths=["tests"]`). Create the venv and install: `python -m venv .venv; .venv\Scripts\pip install -e .[dev]` (torch CPU wheel).
- [ ] **Step 2: Write the failing tests**

```python
def test_resample_length():            # 10 s at 700 Hz -> 1280 samples at 128 Hz
    assert resample(np.zeros(7000), 700).shape == (1280,)
def test_bandpass_ecg_removes_wander_and_mains():
    # 0.2 Hz + 60 Hz sines are attenuated to <5% power; a 10 Hz sine keeps >80%
def test_bandpass_ppg_keeps_pulse_removes_hf():
    # 1.5 Hz kept >80% power; 20 Hz <5%
def test_segment_counts_and_starts():
    w, s = segment(np.arange(5120.), overlap=0.1)
    assert w.shape == (10, 512) and s[1] == 461
    w0, s0 = segment(np.arange(5120.), overlap=0.0)
    assert w0.shape == (10, 512) and s0[1] == 512
def test_minmax_window_range_and_constant():
    assert minmax_window(np.random.randn(512)).min() == -1 and ...max() == 1
    assert np.all(minmax_window(np.ones(512)) == 0)
def test_zscore_ignores_nan():
    z = zscore(np.array([1., 2., np.nan, 3.])); assert np.isnan(z[2]) and abs(np.nanmean(z)) < 1e-9
```

- [ ] **Step 3: Run** `pytest tests/test_signals.py -v`. Expected: FAIL (module not found).
- [ ] **Step 4: Implement `signals.py` and `config.py`.**
  - `resample`: `scipy.signal.resample_poly` with up/down from `Fraction(fs_out/fs_in).limit_denominator(1000)`.
  - ECG: `firwin(numtaps=257, [3,45], pass_zero=False, fs=fs)` + `filtfilt`.
  - PPG: 4th-order Butterworth SOS + `sosfiltfilt`.
  - `segment` stride = `round(win * (1 - overlap))`.
  - Write `conftest.make_paired_signal`.
- [ ] **Step 5: Run** `pytest tests/test_signals.py -v`. Expected: all PASS.
- [ ] **Step 6: Commit** `git add -A; git commit -m "feat: scaffold package and signal preprocessing"`
- [ ] **Explain it:** write `docs/learning/01-signals.md`. Cover what PPG and ECG measure, why 128 Hz is enough, what each filter removes and why, and why z-score per subject.

### Task 2: Peaks, heart rate and window quality *(Person A, week 1)*

**Files:**
- Create: `src/ppg2ecg/peaks.py`, `src/ppg2ecg/quality.py`
- Test: `tests/test_peaks_quality.py`

**Interfaces:**
- Consumes: `config.FS`, `conftest.make_paired_signal`
- Produces: `ecg_rpeaks(ecg: np.ndarray, fs=FS) -> np.ndarray` (neurokit2 `ecg_peaks`, method `"hamilton2002"`), `ppg_peaks(ppg, fs=FS) -> np.ndarray` (neurokit2 `ppg_findpeaks`, method `"elgendi"`), `hr_from_peaks(peaks: np.ndarray, fs=FS) -> float` (60 / median RR, keeping RR in [0.3, 2.0] s; NaN if < 2 valid peaks), `window_ok(ppg_w: np.ndarray, ecg_w: np.ndarray, fs=FS) -> tuple[bool, str]` (reason string: `"ok" | "nan" | "flat" | "clipped" | "no_rpeaks"`)

- [ ] **Step 1: Write the failing tests**

```python
def test_hr_from_synthetic_ecg_and_ppg():
    ppg, ecg, _ = make_paired_signal(72, 0.25, 128, 16)
    assert abs(hr_from_peaks(ecg_rpeaks(ecg)) - 72) < 3
    assert abs(hr_from_peaks(ppg_peaks(ppg)) - 72) < 3
def test_hr_nan_with_fewer_than_two_peaks():
    assert np.isnan(hr_from_peaks(np.array([100])))
def test_window_ok_rejects_nan_and_flat():
    ppg, ecg, _ = make_paired_signal(70, 0.25, 128, 4)
    assert window_ok(ppg, ecg) == (True, "ok")
    bad = ecg.copy(); bad[10] = np.nan; assert window_ok(ppg, bad)[1] == "nan"
    assert window_ok(np.zeros(512), ecg)[1] == "flat"
def test_window_ok_rejects_clipped():
    # PPG with >5% of samples equal to its max -> "clipped"
```

- [ ] **Step 2: Run** `pytest tests/test_peaks_quality.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** `window_ok` checks in this order: any NaN → `"nan"`; `std < 1e-6` of either → `"flat"`; > 5% of PPG samples within 1e-6 of max or min → `"clipped"`; fewer than 2 R-peaks → `"no_rpeaks"`.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: peak detection, HR and window quality checks`
- [ ] **Explain it:** `docs/learning/02-peaks.md`. Cover what an R-peak is, what a PPG systolic peak is, why HR from ECG is the reference, and why wrist PPG peaks fail under motion.

### Task 3: PPG↔ECG lag alignment *(Person A, week 1)*

**Files:**
- Create: `src/ppg2ecg/align.py`
- Test: `tests/test_align.py`

**Interfaces:**
- Consumes: `ecg_rpeaks`, `ppg_peaks`
- Produces: `estimate_lag(ppg, ecg, fs=FS) -> float` (seconds), `apply_lag(ppg, ecg, lag_s: float, fs=FS) -> tuple[np.ndarray, np.ndarray]` (PPG shifted earlier by `lag_s`, both trimmed to equal length), constants `LAG_MIN=0.05, LAG_MAX=0.6, LAG_DEFAULT=0.25, LAG_MIN_BEATS=5`

- [ ] **Step 1: Write the failing tests**

```python
def test_estimate_lag_recovers_known_delay():
    ppg, ecg, _ = make_paired_signal(70, 0.30, 128, 30)
    assert abs(estimate_lag(ppg, ecg) - 0.30) < 0.03
def test_estimate_lag_falls_back_when_no_beats():
    assert estimate_lag(np.random.randn(1280) * 1e-3, np.zeros(1280)) == LAG_DEFAULT
def test_apply_lag_aligns_and_equalises_length():
    ppg, ecg, r = make_paired_signal(70, 0.30, 128, 30)
    p2, e2 = apply_lag(ppg, ecg, 0.30)
    assert len(p2) == len(e2)
    # PPG peak now within ±2 samples of each R-peak
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement `estimate_lag`.** For each R-peak, find the first PPG peak in `[r + LAG_MIN, r + LAG_MAX]` s. Take the median of those delays. If fewer than `LAG_MIN_BEATS` beats are found, return `LAG_DEFAULT`. Clamp to `[LAG_MIN, LAG_MAX]`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: pulse-arrival lag alignment`
- [ ] **Explain it:** `docs/learning/03-align.md`. Cover why the pulse reaches the wrist ~0.2–0.3 s after the R-peak, and why pairs must be aligned for the paired loss and the waveform metrics.

### Task 4: Wrist loaders — PPG-DaLiA and WESAD *(Person A, week 1)*

**Files:**
- Create: `src/ppg2ecg/records.py`, `src/ppg2ecg/loaders/__init__.py`, `loaders/dalia.py`, `loaders/wesad.py`
- Test: `tests/test_loaders_wrist.py` (writes tiny fake `.pkl` files into `tmp_path`)

**Interfaces:**
- Produces:
  ```python
  @dataclass
  class Record:
      subject_id: str        # "dalia_S1", "wesad_S2", "bidmc_01", "capno_0009", "pulsedb_<id>"
      dataset: str           # "dalia" | "wesad" | "bidmc" | "capno" | "pulsedb"
      domain: str            # "wrist" | "hospital"
      ppg: np.ndarray; fs_ppg: float
      ecg: np.ndarray; fs_ecg: float
      age: float             # NaN if unknown
      acc: np.ndarray | None = None; fs_acc: float | None = None      # [n, 3]
      activity: np.ndarray | None = None; fs_activity: float | None = None  # string labels
  ```
- Produces: `load_dalia(root: Path) -> list[Record]` and `load_wesad(root: Path) -> list[Record]`.
  - **DaLiA:** `S{i}/S{i}.pkl` (`pickle.load(..., encoding="latin1")`). Signals: `signal.wrist.BVP` 64 Hz, `signal.wrist.ACC` 32 Hz, `signal.chest.ECG` 700 Hz, `activity` 4 Hz. Age is from `questionnaire["AGE"]`. Activity codes map 0..8 → `["transient","sitting","stairs","table_soccer","cycling","driving","lunch","walking","working"]`.
  - **WESAD:** `S{i}/S{i}.pkl`. Signals: `signal.wrist.BVP` 64 Hz, `signal.wrist.ACC` 32 Hz, `signal.chest.ECG` 700 Hz, `label` 700 Hz. Labels map {1: "wesad_baseline", 2: "wesad_stress", 3: "wesad_amusement", 4: "wesad_meditation"}, anything else → "unknown". Age is parsed from `S{i}_readme.txt` line `Age: NN`.

- [ ] **Step 1: Write the failing tests.** Build a fake DaLiA/WESAD pickle with 20 s of random signals at the real rates. Assert `subject_id`, `domain == "wrist"`, rates, `age` and `activity[0]`. Assert ECG duration ≈ PPG duration (±1 s).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** both loaders, flattening `(n,1)` arrays to 1-D.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Real-data check (Kaggle/Colab, not local).** Download DaLiA (UCI #495) and WESAD to `data/raw/`. Run `python -c "from ppg2ecg.loaders.dalia import load_dalia; r=load_dalia('data/raw/PPG_FieldStudy'); print(len(r), r[0].fs_ppg, r[0].age)"`. Expected: `15 64.0 <age>`. Do the same for WESAD. Expected: `15`.
- [ ] **Step 6: Commit** `feat: Record type and wrist dataset loaders`
- [ ] **Explain it:** `docs/learning/04-wrist-data.md`. Cover how the Empatica E4 measures PPG (green light, reflected), what the chest device records, and how the two are synchronised.

### Task 5: Hospital loaders — BIDMC, CapnoBase, PulseDB *(Person A, week 1)*

**Files:**
- Create: `loaders/bidmc.py`, `loaders/capnobase.py`, `loaders/pulsedb.py`
- Test: `tests/test_loaders_hospital.py` (fake WFDB via `wfdb.wrsamp`, fake `.mat` via `scipy.io.savemat`, fake PulseDB via `h5py`)

**Interfaces:**
- Consumes: `Record`
- Produces:
  - `load_bidmc(root) -> list[Record]`. WFDB records `bidmc01..53`, channels `PLETH` and `II`, 125 Hz. Age comes from `bidmcXX_Fix.txt` (`Age: NN`, `90+` → 90).
  - `load_capnobase(root) -> list[Record]`. Files `*_8min.mat`, fields `signal.pleth.y`, `signal.ecg.y`, `param.samplingrate.pleth/ecg`, `meta.subject.age`. Try `scipy.io.loadmat` and fall back to `h5py` for v7.3.
  - `load_pulsedb(root, max_subjects: int = 800, max_segments_per_subject: int = 20, seed=42) -> list[Record]`. One Record per 10 s segment; the `subject_id` is shared across segments. Subject selection is balanced across age groups `<40, 40–65, 65+` as far as the data allows.

- [ ] **Step 1: Inspect PulseDB before coding (cloud).** Download one PulseDB subset file and list its keys with `h5py.File(...).visit(print)`. Write the real field names (ECG, PPG, subject ID, age, source) as constants at the top of `pulsedb.py`, and note them in `docs/learning/05-hospital-data.md`. **If PulseDB can't be downloaded within 2 hours of trying, use the spec's fallback:** BIDMC + CapnoBase only. Mark `pulsedb` as skipped in `configs/`, and note it for the report.
- [ ] **Step 2: Write the failing tests.** Use one fake file per format. Assert `domain == "hospital"`, rates (125/300/125), parsed age (`90+` → 90.0), and that PulseDB subject balancing returns ≤ `max_subjects` subjects and ≤ `max_segments_per_subject` Records each.
- [ ] **Step 3: Run.** Expected: FAIL.
- [ ] **Step 4: Implement** the three loaders.
- [ ] **Step 5: Run.** Expected: PASS.
- [ ] **Step 6: Real-data check (cloud).** Expected counts: BIDMC 53, CapnoBase 42 (29 aged < 18), PulseDB ≤ 800 subjects.
- [ ] **Step 7: Commit** `feat: hospital dataset loaders`
- [ ] **Explain it:** `docs/learning/05-hospital-data.md`. Cover fingertip transmitted vs wrist reflected PPG, ICU patients vs healthy people, and the age spread across the three datasets.

### Task 6: Splits, windowing and the prepare script *(Person A, week 1)*

**Files:**
- Create: `src/ppg2ecg/splits.py`, `src/ppg2ecg/windows.py`, `scripts/prepare_data.py`
- Test: `tests/test_splits.py`, `tests/test_windows.py`

**Interfaces:**
- Consumes: all loaders, `signals.*`, `align.*`, `quality.window_ok`
- Produces:
  - `make_splits(subjects: dict[str, list[str]], seed=42) -> dict[str, dict[str, list[str]]]` → `{dataset: {"train": [...], "val": [...], "test": [...]}}`. Wrist datasets: 10/2/3. Hospital: `n_val = n_test = max(1, round(0.1 n))`, the rest train.
  - `save_splits(splits, path)` / `load_splits(path)` (JSON).
  - ```python
    @dataclass
    class WindowSet:
        ppg: np.ndarray; ecg: np.ndarray          # float32 [N, 512] in [-1, 1]
        subject: np.ndarray; dataset: np.ndarray; domain: np.ndarray   # str [N]
        start_s: np.ndarray                       # float [N], start time within its record
        record_idx: np.ndarray                    # int [N], to know which windows are contiguous
        age: np.ndarray; motion: np.ndarray       # float [N], NaN if unknown
        activity: np.ndarray                      # str [N], "unknown" if none
        def save(self, path) -> None; @classmethod def load(cls, path) -> "WindowSet"
        def select(self, mask: np.ndarray) -> "WindowSet"
    ```
  - `build_windows(records: list[Record], overlap: float) -> tuple[WindowSet, QualityReport]`, where `QualityReport = dict[str, Counter]` (reason counts per dataset).
  - Pipeline per record:
    1. Resample PPG/ECG to 128 Hz and truncate both to the shorter duration.
    2. Filter.
    3. `estimate_lag` + `apply_lag`.
    4. z-score with the subject's pooled mean/std.
    5. `segment`.
    6. `window_ok`.
    7. `minmax_window`.
  - Metadata per window: `motion` = std of the wrist ACC magnitude over the window's time span (NaN if no ACC); `activity` = majority label over the span (`"unknown"` if none).
  - `scripts/prepare_data.py --raw data/raw --out data/windows` writes:
    - `splits/splits.json` (only if absent; never regenerated once committed)
    - `data/windows/{dataset}_{train|val|test}.npz` (train with `TRAIN_OVERLAP`, val/test with `EVAL_OVERLAP`)
    - `data/windows/quality_log.csv`

- [ ] **Step 1: Write the failing tests**

```python
def test_splits_counts_and_disjoint():
    s = make_splits({"dalia": [f"dalia_S{i}" for i in range(1,16)],
                     "bidmc": [f"bidmc_{i:02d}" for i in range(1,54)]})
    assert [len(s["dalia"][k]) for k in ("train","val","test")] == [10,2,3]
    assert [len(s["bidmc"][k]) for k in ("train","val","test")] == [43,5,5]
    for d in s.values(): assert not (set(d["train"]) & set(d["test"]))
def test_splits_deterministic():
    assert make_splits(x, seed=42) == make_splits(x, seed=42)
def test_build_windows_keeps_ppg_ecg_time_aligned():
    # Record with PPG at 64 Hz and ECG at 700 Hz from make_paired_signal (lag 0.25 s, 60 s):
    # in every window, each R-peak has a PPG peak within ±3 samples after alignment
def test_build_windows_drops_nan_windows():
    # insert NaN run of 2 s into ECG -> windows covering it are absent; report["x"]["nan"] >= 1
def test_windowset_roundtrip(tmp_path): save -> load -> arrays equal
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** `splits.py`, `windows.py` and the script.
- [ ] **Step 4: Run** `pytest -v`. Expected: all PASS.
- [ ] **Step 5: Real run (cloud).** Run `python scripts/prepare_data.py --raw data/raw --out data/windows`. Expected: one `.npz` per dataset × split, and `quality_log.csv`. Confirm the wrist test set has 6 subjects. Commit `splits/splits.json`.
- [ ] **Step 6: Upload** `data/windows/` as a **private Kaggle Dataset** named `ppg2ecg-windows`, so training sessions don't redo preprocessing.
- [ ] **Step 7: Commit** `feat: subject splits, windowing and prepare script`
- [ ] **Explain it:** `docs/learning/06-splits.md`. Cover why we split by subject (leakage), why test windows don't overlap, and what the quality log says about how dirty wrist data is. Draft this as a slide.

### Task 7: Torch datasets and motion augmentation *(Person B, week 1)*

**Files:**
- Create: `src/ppg2ecg/augment.py`, `src/ppg2ecg/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: `WindowSet`
- Produces:
  - `add_motion_noise(ppg_w: np.ndarray, rng: np.random.Generator) -> np.ndarray`. Applies baseline wander (sine 0.1–0.5 Hz, amplitude 0.2–0.8), 0–3 spikes (amplitude 1–3, width 5–20 samples) and an optional amplitude drop (one segment of 0.5–1.5 s scaled by 0.2–0.5), then re-applies `minmax_window`.
  - `UnpairedWindows(ppg: WindowSet, ecg: WindowSet, augment_p: float = 0.0, seed=42)`. Each item is `(ppg[i], ecg[j])`, where `j` is drawn independently each epoch. Tensors are `[1, 512]` float32.
  - `PairedWindows(ws: WindowSet, augment_p: float = 0.0)`. Each item is `(ppg[i], ecg[i])`.
  - `concat_windowsets(sets: list[WindowSet]) -> WindowSet`.

- [ ] **Step 1: Write the failing tests.** Check item shapes `[1,512]`. `UnpairedWindows` gives ECG index ≠ PPG index for most items over 100 draws. `PairedWindows` keeps pairs. `add_motion_noise` output stays in [-1, 1], differs from its input, and is deterministic for a fixed seed.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: torch datasets and PPG motion augmentation`
- [ ] **Explain it:** `docs/learning/07-data.md`. Cover what "unpaired" means for a CycleGAN, and why motion noise on clean hospital PPG might help on the wrist.

### Task 8: Networks — attention U-Net and dual discriminators *(Person B, week 1)*

**Files:**
- Create: `src/ppg2ecg/models/__init__.py`, `models/generator.py`, `models/discriminators.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Produces:
  - `AttentionUNet1d(width_mult: float = 1.0)`. Maps `[B,1,512] → [B,1,512]` with a tanh output.
    - Encoder: 6 blocks with filters `(64,128,256,512,512,512) × width_mult`, `Conv1d(k=16, s=2, p=7)`, LayerNorm over (C, L) (none on block 1), LeakyReLU(0.2).
    - Decoder: mirrored with `ConvTranspose1d(k=16, s=2, p=7)`, LayerNorm and ReLU. Each skip passes through an additive attention gate (gating signal = decoder feature) before being concatenated.
  - `log_stft(x: Tensor) -> Tensor`. Maps `[B,1,512] → [B,1,128,128]`: `torch.stft(n_fft=255, hop_length=4, window=hann(255), center=True, return_complex=True)`, then magnitude, then `log(|X| + 1e-10)`, then crop time frames to 128. Must be differentiable.
  - `TimeDiscriminator(width_mult=1.0)`. Input `[B,1,512]`. Four `Conv1d(k=16, s=2, p=7)` layers with filters `(64,128,256,512) × width_mult`, LayerNorm + LeakyReLU, then `Conv1d(→1, k=16, p=7)` to give a patch output `[B,1,L']`.
  - `FreqDiscriminator(width_mult=1.0)`. Input `[B,1,512]`; applies `log_stft` internally. Four `Conv2d(k=7, s=2, p=3)` layers `(64,128,256,512) × width_mult`, then `Conv2d(→1, k=7, p=3)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_generator_shape_and_range():
    y = AttentionUNet1d(0.5)(torch.randn(4,1,512)); assert y.shape == (4,1,512) and y.abs().max() <= 1
def test_log_stft_shape_and_grad():
    x = torch.randn(2,1,512, requires_grad=True); s = log_stft(x)
    assert s.shape == (2,1,128,128); s.sum().backward(); assert x.grad is not None
def test_discriminators_patch_outputs():
    assert TimeDiscriminator(0.5)(torch.randn(2,1,512)).dim() == 3
    assert FreqDiscriminator(0.5)(torch.randn(2,1,512)).dim() == 4
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Print parameter counts for `width_mult` 1.0 and 0.5 in the test output (`-s`), and note them in the learning doc.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: attention U-Net generator and time/frequency discriminators`
- [ ] **Explain it:** `docs/learning/08-networks.md`. Cover what U-Net skip connections carry, what the attention gate does, and why a frequency discriminator catches unrealistic ECG that the time discriminator misses.

### Task 9: Losses and the CycleGAN training step *(Person B, week 2)*

**Files:**
- Create: `src/ppg2ecg/losses.py`, `src/ppg2ecg/trainer.py` (step logic only in this task)
- Test: `tests/test_trainer_step.py`

**Interfaces:**
- Consumes: networks from Task 8.
- Produces:
  - `lsgan_d_loss(real_logits, fake_logits) -> Tensor`, `lsgan_g_loss(fake_logits) -> Tensor`, `l1(a, b) -> Tensor`. **[Our call: LSGAN (MSE) adversarial loss instead of the paper's log loss, because it trains more stably. Note it in the report.]**
  - `LossWeights(alpha=3.0, beta=1.0, lam=30.0, paired=0.0)`.
  - `CycleGANTrainer(width_mult: float, weights: LossWeights, use_freq_disc: bool = True, lr: float = 1e-4, device: str = "cpu", amp: bool = False)`. Fields: `G_E` (PPG→ECG), `G_P` (ECG→PPG), `D_tE, D_tP, D_fE, D_fP`, `opt_G`, `opt_D`.
  - `CycleGANTrainer.train_step(ppg: Tensor, ecg: Tensor, paired: bool) -> dict[str, float]`. Generator loss = `α·(adv_t E + adv_t P) + β·(adv_f E + adv_f P) + λ·(cyc_PPG + cyc_ECG) + paired·L1(G_E(ppg), ecg)` (the paired term applies only when `paired` is true and `weights.paired > 0`). Then the discriminator update. Returns every loss term as a float.

- [ ] **Step 1: Write the failing tests**

```python
def test_train_step_returns_finite_losses():
    t = CycleGANTrainer(0.25, LossWeights()); out = t.train_step(torch.randn(4,1,512).tanh(), torch.randn(4,1,512).tanh(), paired=False)
    assert {"g_total","d_total","cyc","adv_t","adv_f"} <= out.keys() and all(np.isfinite(v) for v in out.values())
def test_paired_term_only_when_enabled():
    assert CycleGANTrainer(0.25, LossWeights()).train_step(p, e, paired=True)["paired_l1"] == 0
    assert CycleGANTrainer(0.25, LossWeights(paired=10)).train_step(p, e, paired=False)["paired_l1"] == 0
    assert CycleGANTrainer(0.25, LossWeights(paired=10)).train_step(p, e, paired=True)["paired_l1"] > 0
def test_no_freq_disc_skips_freq_terms():
    out = CycleGANTrainer(0.25, LossWeights(), use_freq_disc=False).train_step(p, e, paired=False); assert out["adv_f"] == 0
def test_overfit_tiny_batch_reduces_cycle_loss():
    # 50 steps on one fixed batch of 8 synthetic pairs: final cyc < 0.5 * first cyc
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS (CPU; < 2 min).
- [ ] **Step 5: Commit** `feat: CycleGAN losses and training step`
- [ ] **Explain it:** `docs/learning/09-losses.md`. Cover each loss term in one sentence, why λ = 30 is much larger than the adversarial weights, and what "cycle-consistency" forces.

### Task 10: Training loop, configs, checkpoint/resume, time budget *(Person B, week 2)*

**Files:**
- Modify: `src/ppg2ecg/trainer.py` (add `fit`, `save`, `load`)
- Modify: `src/ppg2ecg/config.py` (add `ExperimentConfig`)
- Create: `scripts/train.py`, `configs/e1.yaml`
- Test: `tests/test_trainer_fit.py`

**Interfaces:**
- Consumes: `WindowSet`, `UnpairedWindows`, `PairedWindows`, `CycleGANTrainer.train_step`, and `metrics.hr_series` / `metrics.hr_mae` from **Task 11**. **Ordering:** Person A finishes Task 11 at the start of week 2, before this task's Step 3.
- Produces:
  - ```python
    @dataclass
    class ExperimentConfig:
        name: str
        train_sets: list[str]          # e.g. ["bidmc_train","capno_train","pulsedb_train"]
        val_sets: list[str]            # used for checkpoint selection + logging
        paired: bool = False
        init_from: str | None = None   # checkpoint path to fine-tune from (E2)
        epochs: int = 15; decay_start_epoch: int = 10
        batch_size: int = 128; lr: float = 1e-4; width_mult: float = 0.5
        loss: LossWeights = LossWeights(); use_freq_disc: bool = True
        augment_p: float = 0.0; max_hours: float = 6.0; amp: bool = True
        max_subjects_per_set: int | None = None   # E2-small: 5
        @classmethod def from_yaml(cls, path) -> "ExperimentConfig"
    ```
  - `CycleGANTrainer.fit(cfg: ExperimentConfig, windows_dir: Path, ckpt_dir: Path, resume: bool, max_epochs_this_run: int | None = None) -> Path`. Returns the path of `best.pt`. `max_epochs_this_run` exists so tests can simulate a session dying.
    - After each epoch: save `last.pt` (all nets, both optimizers, scheduler, epoch, RNG states, elapsed hours).
    - Compute **val HR MAE of generated ECG** (via `metrics.hr_mae` from Task 11) and keep `best.pt` by the lowest value.
    - Stop cleanly once elapsed > `max_hours`.
  - LR schedule: constant until `decay_start_epoch`, then linear to 0 at `epochs`.
  - `scripts/train.py <config.yaml> --windows <dir> --ckpt <dir> [--resume]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_fit_two_epochs_writes_checkpoints(tmp_path):   # tiny synthetic WindowSets saved to tmp_path, width 0.125
    best = trainer.fit(cfg(epochs=2), tmp_path/"w", tmp_path/"c", resume=False)
    assert (tmp_path/"c"/"last.pt").exists() and best.exists()
def test_resume_continues_epoch_and_lr(tmp_path):
    # fit epochs=1 of a 3-epoch config (simulate kill via max_epochs_this_run=1), then resume:
    # resumed run starts at epoch 1, and optimizer lr at start equals the lr saved, not 1e-4 reset
def test_time_budget_stops_and_saves(tmp_path):
    # max_hours = 1e-6 -> fit returns after first epoch with last.pt saved
def test_finetune_loads_init_weights(tmp_path):
    # init_from=<ckpt>: G_E weights equal the checkpoint's before the first step
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Write `configs/e1.yaml`: hospital train sets, `paired: false`, `width_mult: 0.5`, `epochs: 15`, `decay_start_epoch: 10`.
- [ ] **Step 4: Run** `pytest -v`. Expected: all PASS.
- [ ] **Step 5: Overfit sanity check (Kaggle GPU).** Train on 256 windows from one BIDMC subject for 30 epochs. Expected: generated ECG overlays visibly match the real ECG; RMSE < 0.15. If not, debug before Task 13.
- [ ] **Step 6: Throughput check (Kaggle GPU).** Time one epoch of E1. If 15 epochs exceed 6 h, lower in this order: `width_mult` 0.5 → 0.375, then PulseDB `max_subjects` 800 → 400, then `epochs` 15 → 10. Record the final sizing in `docs/learning/10-training.md` as a deviation from the paper.
- [ ] **Step 7: Commit** `feat: training loop with checkpoint/resume and time budget`
- [ ] **Explain it:** `docs/learning/10-training.md`. Cover what an epoch is, why the LR decays, why "best" is chosen on validation and never on test, and how resume works.

### Task 11: Metrics *(Person A, week 2)*

**Files:**
- Create: `src/ppg2ecg/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: `peaks.*`
- Produces:
  - `rmse(a, b) -> float`
  - `prd(a, b) -> float` (`100 * sqrt(sum((a-b)^2) / sum(a^2))`, with `a` = real)
  - `frechet(a, b) -> float` (discrete Fréchet distance via an O(n²) dynamic program, numba-jitted)
  - `hr_series(signals: list[np.ndarray], kind: Literal["ecg","ppg"], fs=FS) -> np.ndarray` (one HR per segment, NaN on failure)
  - `impute_carry_forward(hr: np.ndarray, groups: np.ndarray, first_fallback: float = 75.0) -> np.ndarray`
  - `hr_mae(hr_est, hr_ref, groups) -> dict` with keys `mae` (after carry-forward imputation of failed estimates, within each subject in time order), `failure_rate` and `n`. Windows where the *reference* HR fails are excluded for both methods.

- [ ] **Step 1: Write the failing tests**

```python
def test_rmse_prd_zero_for_identical(): assert rmse(x, x) == 0 and prd(x, x) == 0
def test_frechet_known_value(): assert frechet(np.zeros(5), np.ones(5)) == pytest.approx(1.0)
def test_hr_mae_counts_failures_with_carry_forward():
    est = np.array([70, np.nan, 80.]); ref = np.array([70, 72, 80.]); g = np.array(["s1"]*3)
    r = hr_mae(est, ref, g); assert r["failure_rate"] == pytest.approx(1/3) and r["mae"] == pytest.approx(2/3)
def test_hr_mae_excludes_reference_failures():
    r = hr_mae(np.array([70, 75.]), np.array([70, np.nan]), np.array(["s1"]*2)); assert r["n"] == 1
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: waveform and heart-rate metrics`
- [ ] **Explain it:** `docs/learning/11-metrics.md`. Cover what RMSE, PRD and Fréchet each reward and miss, and why failed HR estimates are imputed instead of dropped (dropping them would flatter a method that fails often).

### Task 12: Evaluation, breakdowns and plots *(Person A, week 2)*

**Files:**
- Create: `src/ppg2ecg/evaluate.py`, `src/ppg2ecg/plots.py`, `scripts/evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `WindowSet`, `metrics.*`, `CycleGANTrainer.load`
- Produces:
  - `predict(G_E: nn.Module, ws: WindowSet, batch_size=256, device="cuda") -> np.ndarray` (generated ECG `[N,512]`).
  - `stitch_segments(ws: WindowSet, signals: np.ndarray, seconds: int) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]`. Concatenates *contiguous* windows (same `record_idx`, consecutive `start_s` 4 s apart) into segments of `seconds` ∈ {4, 8, 16}, dropping incomplete tails. Returns the segments, a subject per segment and an index of the first window per segment.
  - `evaluate(ws: WindowSet, gen_ecg: np.ndarray, low_motion_threshold: float | None) -> Results`. `Results` holds DataFrames:
    - `waveform` (RMSE/PRD/FD overall, per dataset, per subject; FD on ≤ 1000 randomly sampled windows, seed 42)
    - `hr` (rows: window length 4/8/16 s × method {gen_ecg, ppg}; columns: mae, failure_rate, n)
    - `hr_per_subject`
    - `by_activity`
    - `by_age_group` (`<18, 18–40, 40–65, 65+`)
    - `low_motion` (hr table restricted to `motion < threshold`, plus `coverage_pct`)
    - The **hard-bar verdict** at each window length, as `gen_ecg_mae < ppg_mae`.
  - `choose_motion_threshold(ws_wrist_train: WindowSet) -> float`: 90th percentile of `motion` over DaLiA "sitting" windows in **wrist-train**.
  - `scripts/evaluate.py <ckpt> --sets dalia_test,wesad_test --windows <dir> --out outputs/<exp>/<split>` writes the tables as CSV, `summary.json` and plots (good/median/worst overlays per dataset, spectrogram pair, HR bar chart gen vs PPG).

- [ ] **Step 1: Write the failing tests**

```python
def test_perfect_generator_scores_zero(tmp_path):
    # gen_ecg = ws.ecg  ->  waveform rmse 0; hr gen_ecg mae 0 at 4/8/16 s
def test_stitch_only_contiguous():
    # windows from 2 records, gap in record 0 -> no 8 s segment spans the gap or crosses records
def test_breakdowns_handle_unknown_activity_and_nan_motion():
    # WESAD-like windows with activity "unknown" and motion NaN: evaluate runs;
    # "unknown" absent from by_activity; low_motion excludes NaN-motion windows and reports coverage
def test_hard_bar_verdict_columns():
    # results.hr has rows for 4/8/16 s and both methods; verdict dict keyed by window length
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest -v`. Expected: all PASS.
- [ ] **Step 5: Commit** `feat: evaluation, breakdowns and plots`
- [ ] **Explain it:** `docs/learning/12-evaluation.md`. Cover how to read each table, the fair-comparison rules, and why the low-motion number is never the headline.

### Task 13: Kaggle runner and E1 — hospital-only *(Person B runs it, Person A evaluates; week 2)*

**Files:**
- Create: `notebooks/kaggle_run.ipynb`, `configs/e1.yaml` (from Task 10)

**Interfaces:**
- Consumes: `scripts/train.py`, `scripts/evaluate.py`, Kaggle dataset `ppg2ecg-windows`
- Produces: `checkpoints/e1/best.pt` (saved to Kaggle output and copied to Google Drive), `outputs/e1/{val,test}/`

- [ ] **Step 1: Build the notebook.** Cells:
  1. `git clone https://<token>@github.com/<team>/ppg2ecg` (token from a Kaggle Secret), then `pip install -e ./ppg2ecg`.
  2. Attach `ppg2ecg-windows`.
  3. `python scripts/train.py configs/e1.yaml --windows /kaggle/input/ppg2ecg-windows --ckpt /kaggle/working/ckpt/e1 --resume --mirror <persistent dir>`. `--mirror` copies `last.pt`, `best.pt` and `log.csv` there after every epoch, and `--resume` restores from it when `--ckpt` is empty. Colab: `--mirror /content/drive/MyDrive/ppg2ecg/ckpt/e1` (mount Drive first). Kaggle: a directory that outlives the session, e.g. a synced Drive folder; `/kaggle/working` alone is lost when a session dies.
  4. If PulseDB is unavailable, remove `pulsedb_train` and `pulsedb_val` from `configs/e1.yaml` (missing sets are an error).
- [ ] **Step 2: Run E1.** Expected: finishes within 6 h, with `best.pt` and a loss log. If the session dies, rerun the same cell; `--resume` continues.
- [ ] **Step 3: Evaluate E1** on hospital-val, hospital-test, wrist-val and wrist-test. Expected output: `outputs/e1/*/summary.json`.
- [ ] **Step 4: Record** E1 numbers in `docs/results.md` (table: experiment × {hospital-test waveform, wrist-test waveform, wrist-test HR gen vs PPG at 4/8/16 s}). Add the **sitting-only gap**: E1 wrist-test HR MAE on DaLiA `sitting` windows vs E1 hospital-test. Commit `docs/results.md`.
- [ ] **Explain it:** both members write two sentences in `docs/results.md` on what the hospital→wrist gap shows.

### Task 14: E2 (main), E2-small and E3 *(Person B, week 3)*

**Files:**
- Create: `configs/e2.yaml` (`init_from: e1/best.pt`, train on `dalia_train`+`wesad_train`, `epochs: 8`, `decay_start_epoch: 4`), `configs/e2_small.yaml` (as E2 with `max_subjects_per_set` chosen so the total is 5 wrist subjects: DaLiA 3 + WESAD 2), `configs/e3.yaml` (no `init_from`; hospital + wrist train sets mixed; same epochs and budget as E1)

- [ ] **Step 1: Run E2,** then evaluate on wrist-val and wrist-test. Record in `docs/results.md`.
- [ ] **Step 2: Run E3,** then evaluate. Record the fine-tune vs mix comparison.
- [ ] **Step 3: Run E2-small only if** the remaining weekly GPU quota is > 15 h; otherwise skip it and note that in results.
- [ ] **Step 4: Check the hard bar** on **wrist-val** (not test) for E2: `gen_ecg_mae < ppg_mae` at 4/8/16 s. Write the verdict in `docs/results.md`.
- [ ] **Step 5: Commit** configs + results.
- [ ] **Explain it:** why fine-tuning might beat mixing (or not), in your own words, from the numbers.

### Task 15: E2+ — improvement levers until the bar is met *(Person B: levers 2, 3, 5; Person A: levers 1, 4; week 3)*

**Files:**
- Create: `configs/levers/l2_paired.yaml`, `l3_aug_pretrain.yaml` + `l3_aug_finetune.yaml`, `l5_longer_finetune.yaml`

Keep a lever **only if it lowers wrist-val HR MAE of the generated ECG.** Each kept lever becomes the base for the next. Log every attempt (kept or not) in `docs/results.md` with its wrist-val numbers.

- [ ] **Lever 1 — longer HR window (eval only).** Use the 8 s and 16 s rows already produced by `evaluate`. Choose the window length on wrist-val. The PPG baseline uses the same length.
- [ ] **Lever 2 — paired L1.** E2 with `paired: true`, `loss.paired: 10.0`. Evaluate on wrist-val.
- [ ] **Lever 3 — motion-augmented pretraining.** Re-run E1 with `augment_p: 0.5` (≤ 6 h), then fine-tune as E2 with the kept levers. Evaluate.
- [ ] **Lever 4 — accelerometer gating (eval only).** Compute `choose_motion_threshold` on wrist-train, then report the `low_motion` table with coverage. **Secondary result only.** It never replaces the all-windows verdict.
- [ ] **Lever 5 — longer fine-tune.** `epochs: 16`, `decay_start_epoch: 8` on the best config so far. Stop early if wrist-val HR MAE rises for 3 epochs.
- [ ] **Select the final model:** the config with the lowest wrist-val generated-ECG HR MAE. Only now run it **once** on **wrist-test** and record the final verdict at the chosen window length, all windows, per subject. If the bar isn't met after all levers, record that plainly, with the best result and the analysis (spec §8).
- [ ] **Commit** configs + results.
- [ ] **Explain it:** one slide per lever: why it should help, and what actually happened.

### Task 16: Optional extras — E4 and E5 *(week 4, only if the bar is met and GPU quota remains)*

**Files:**
- Create: `configs/e4.yaml` (wrist-only from scratch), `configs/e5.yaml` (final config with `use_freq_disc: false`)

- [ ] **Step 1: Run E4,** then evaluate on wrist-test. This shows what the hospital data adds.
- [ ] **Step 2: Run E5,** then evaluate on wrist-test. This shows what the frequency discriminator adds.
- [ ] **Step 3: Record** both, then commit.

### Task 17: Report, slides and rehearsal *(both, week 4)*

**Files:**
- Create: `docs/report.md` (export to PDF), `docs/slides/` (deck), `docs/figures/` (from `outputs/*/plots`)

- [ ] **Step 1: Write the report.** Sections:
  1. Problem
  2. Background (PPG/ECG, GAN/CycleGAN, CardioGAN)
  3. Data and the four mismatches
  4. Method (with all deviations from the paper: LSGAN, width_mult, epochs, PulseDB subset)
  5. Experiments E1–E3 and E2+ levers
  6. Results (hard-bar verdict first, then waveform metrics, then the age, activity, sitting-only and per-dataset breakdowns, with comparison to CardioGAN's published numbers and caveats)
  7. Limitations: light vs population can't be separated; there are no elderly wrist subjects; the data is mostly sinus rhythm; BIDMC/MIMIC patient overlap is possible
  8. Future work (approach C)
- [ ] **Step 2: Build the slides.** Person A presents data, mismatches and evaluation; Person B presents model, training and levers. Include a demo figure: wrist PPG in → generated vs real ECG, plus the HR comparison.
- [ ] **Step 3: Rehearse twice.** Each person answers 5 questions on the *other* person's half. Use questions from the "Explain it" notes, e.g. "Why split by subject?", "What does the frequency discriminator add?", "Is the low-motion number your headline?".
- [ ] **Step 4: Commit** `docs: report and slides`.
