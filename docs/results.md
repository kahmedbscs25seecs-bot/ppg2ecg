# Results log

Every number that may end up in the report or the slides goes here, with where it came from.
Newest stage at the bottom. Screenshots live in [`figures/`](figures/).

---

## Stage C3 · Data preparation (2026-12-06)

**Source:** `notebooks/02_prepare_windows.ipynb`, Steps 6–8, run in Colab on the full data.
Output windows on Drive: `MyDrive/ppg2ecg/windows/`. Split file: `MyDrive/ppg2ecg/splits/splits.json` (seed 42).
Preparation took 29.5 minutes on a free Colab CPU.

### Table 1 · Prepared windows per dataset and split (Step 7)

Each window is 4 s of PPG + ECG at 128 Hz (512 samples). `people` = distinct subjects.
Train windows overlap 10 %; validation and test windows don't overlap.

| File | Windows | People | Hours | Age range |
|---|---:|---:|---:|---|
| bidmc_train | 5,668 | 43 | 6.3 | 19–90 |
| bidmc_val | 590 | 5 | 0.7 | 64–78 |
| bidmc_test | 580 | 5 | 0.6 | 26–90 |
| capno_train | 4,389 | 34 | 4.9 | 1–59 |
| capno_val | 474 | 4 | 0.5 | 3–47 |
| capno_test | 475 | 4 | 0.5 | 7–63 |
| pulsedb_train | 25,579 | 640 | 28.4 | 5–90 |
| pulsedb_val | 3,198 | 80 | 3.6 | 8–81 |
| pulsedb_test | 3,199 | 80 | 3.6 | 0–86 |
| dalia_train | 24,169 | 10 | 26.9 | 21–55 |
| dalia_val | 4,280 | 2 | 4.8 | 34–43 |
| dalia_test | 6,322 | 3 | 7.0 | 25–28 |
| wesad_train | 15,933 | 10 | 17.7 | 24–35 |
| wesad_val | 2,759 | 2 | 3.1 | 27–28 |
| wesad_test | 4,603 | 3 | 5.1 | 25–29 |

![Step 7 summary table](figures/c3_windows_summary.png)

**Totals**

| Group | Windows | People | Hours |
|---|---:|---:|---:|
| Hospital (BIDMC + CapnoBase + PulseDB), all splits | 44,152 | 895 | 49.1 |
| Hospital, **train** | 35,636 | 717 | 39.6 |
| Wrist (DaLiA + WESAD), all splits | 58,066 | 30 | 64.6 |
| Wrist, **train** | 40,102 | 20 | 44.6 |
| Wrist, **test** (locked until the final run) | 10,925 | 6 | 12.1 |
| **Everything** | **102,218** | **925** | **113.7** |

### Table 2 · Why windows were dropped (Step 8)

Percent of each dataset's windows, all splits together. `ok` = kept.

| Dataset | Clipped | No R-peaks | Kept (ok) | Windows before checks |
|---|---:|---:|---:|---:|
| BIDMC | 1.0 % | 0.0 % | 99.0 % | 6,909 |
| CapnoBase | 2.4 % | 0.1 % | 97.5 % | 5,474 |
| PulseDB | 0.0 % | 0.1 % | 99.9 % | 32,000 |
| DaLiA (wrist) | 0.0 % | 0.0 % | 100.0 % | 34,771 |
| WESAD (wrist) | 0.0 % | 0.0 % | 100.0 % | 23,295 |

No `nan` or `flat` windows occurred in any dataset.

![Step 8 quality table](figures/c3_quality_drops.png)

### What these tables say (talking points for the slides)

1. **Two kinds of data, about the same amount of each.** About 40 hours of hospital training data from 717 patients, and 45 hours of wrist training data from only 20 people. The hospital data is *wide* (many people); the wrist data is *deep* (a few people, hours each). That's why we pretrain on hospital data, to learn what ECGs look like across many hearts, then adapt to the wrist.

2. **The age challenge is covered on the hospital side, not the wrist side.**
   - Hospital data spans **ages 0–90**: CapnoBase brings children (from 1 year), BIDMC and PulseDB bring elderly ICU and surgical patients.
   - The wrist datasets are all **young-to-middle-aged adults (21–55)**, and the wrist *test* people are all **25–29**.
   - So the age breakdown in our evaluation can only be done on hospital test data. **This is a limitation to state honestly in the report:** we cannot show how the wrist model works on older people, because no public wrist dataset with paired ECG has them.

3. **"Very few windows dropped" does not mean the wrist data is clean.** We only drop a window when the *sensor failed* (clipped, flat, missing) or the chest ECG has *no detectable heartbeats* (so there's no trustworthy target). Windows where the wrist PPG is corrupted by **movement are kept on purpose**: that's what a real watch sees, and the model must cope with it. The messiness shows in the waveforms (notebook 02, Step 9), not in this table.

4. **Clipping happens on the hospital finger sensors, not the wrist.** BIDMC (1 %) and CapnoBase (2.4 %) have windows where the PPG hit the sensor's maximum ("saturated"). The wrist watch never clipped.

5. **The test is fair: split by person.** Every person is in exactly one of train, validation or test, chosen by a fixed random seed. No test person's heartbeat was ever seen in training.

### Things to double-check later

- `pulsedb_test` lists a minimum age of **0**. It may be a real infant in VitalDB, or a missing age stored as 0. Before quoting an age range, check: `w = WindowSet.load('.../pulsedb_test.npz'); print(sorted(set(w.age))[:5])`.
- `splits.json` still needs to be committed to the repo (`splits/splits.json`) as the permanent record of who is in which split.

### Figure · Prepared windows, hospital vs wrist (Step 9)

Blue = PPG (model input), red = ECG (target), after filtering, alignment and scaling. Each panel is one 4-second window.

![Hospital vs wrist windows](figures/c3_windows_hospital_vs_wrist.png)

**Main slide figure.** Top two (hospital: PulseDB age 78, BIDMC age 37): one smooth PPG pulse per ECG spike, lined up. The BIDMC panel shows the alignment working almost perfectly. Bottom two (wrist: DaLiA *walking*, WESAD): the ECG is still clean, but the PPG has extra bumps from movement that don't match any heartbeat. **This is the problem the project solves in one picture.**

![Harder cases](figures/c3_windows_hard_cases.png)

**Backup / "limitations" figure.**
- PulseDB age 79: mostly regular, but one beat's ECG has a different shape. That's real heart irregularity, which the model will find hard to reproduce from the PPG alone.
- BIDMC age 86: irregular beat spacing and a weak, wandering PPG. Elderly ICU patients often have arrhythmias.
- WESAD *stress*: the PPG almost loses the pulse while the ECG is fine.

These are good to show when asked "where will your model fail?".

### Table 3 · Wrist motion by activity, DaLiA training people (Step 10)

`mean_motion` = how much the wrist accelerometer shook during a window (standard deviation of the acceleration magnitude; only the comparison between rows matters). Sorted from calmest to most active.

| Activity | Windows | Mean motion |
|---|---:|---:|
| sitting | 1,685 | 0.010 |
| working (at a desk) | 3,022 | 0.030 |
| lunch | 5,202 | 0.055 |
| driving | 2,552 | 0.097 |
| transient (between activities) | 6,570 | 0.185 |
| table soccer | 838 | 0.195 |
| walking | 1,714 | 0.253 |
| stairs | 1,253 | 0.275 |
| cycling | 1,333 | 0.282 |

![Motion by activity](figures/c3_dalia_motion_by_activity.png)

**Talking point:** cycling shakes the wrist about **28× more** than sitting. In the final evaluation (`by_activity.csv`), we expect heart-rate error from the wrist PPG to grow down this table. The key question is whether our generated ECG grows *less*. "Sitting" is the fair comparison with hospital data, because it removes motion and leaves only the sensor and population differences.

### The split (Step 11)

Committed as [`splits/splits.json`](../splits/splits.json); it must never change. Checked: no person appears in more than one split.

| Dataset | Train | Val | Test |
|---|---:|---:|---:|
| BIDMC | 43 | 5 | 5 |
| CapnoBase | 34 | 4 | 4 |
| PulseDB | 640 | 80 | 80 |
| DaLiA | 10 | 2 | 3 |
| WESAD | 10 | 2 | 3 |

Wrist test people: DaLiA S2, S4, S15; WESAD S2, S4, S17. (DaLiA and WESAD are separate studies, so DaLiA's "S2" and WESAD's "S2" are different people.)

---

## Stage C5 · E1 run 1: hospital only, unpaired (2026-12-07)

**Source:** `notebooks/03_first_training.ipynb` Step 9, Colab T4 GPU. Config `configs/e1.yaml` unchanged: 15 epochs, width_mult 0.5, batch 128, lr 1e-4, α=3, β=1, λ=30, paired 0, frequency discriminator on. Checkpoint: `MyDrive/ppg2ecg/ckpt/e1/best.pt` (= epoch 15).

| Epoch | cyc | adv_t | d_t | d_f | val HR MAE (bpm) | fail |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.388 | 1.182 | 0.366 | 0.0496 | 47.15 | 0.000 |
| 2 | 0.179 | 0.855 | 0.419 | 0.0038 | 23.01 | 0.000 |
| 3 | 0.146 | 0.874 | 0.389 | 0.0019 | 29.28 | 0.0002 |
| 4 | 0.135 | 1.201 | 0.305 | 0.1330 | 24.12 | 0.000 |
| 5 | 0.113 | 1.371 | 0.247 | 0.0029 | 29.04 | 0.0002 |
| 6 | 0.107 | 1.456 | 0.202 | 0.0017 | 27.38 | 0.0002 |
| 7 | 0.101 | 1.525 | 0.175 | 0.0016 | 26.28 | 0.000 |
| 8 | 0.096 | 1.612 | 0.141 | 0.0508 | 25.61 | 0.0005 |
| 9 | 0.089 | 1.600 | 0.149 | 0.0108 | 24.40 | 0.000 |
| 10 | 0.088 | 1.633 | 0.133 | 0.0049 | 26.55 | 0.000 |
| 11 | 0.088 | 1.663 | 0.121 | 0.0036 | 27.24 | 0.000 |
| 12 | 0.078 | 1.709 | 0.100 | 0.0012 | 25.30 | 0.000 |
| 13 | 0.070 | 1.711 | 0.094 | 0.0008 | 23.82 | 0.000 |
| 14 | 0.065 | 1.673 | 0.098 | 0.0006 | 23.25 | 0.000 |
| 15 | 0.062 | 1.653 | 0.090 | 0.0005 | **22.65** | 0.000 |

Wall time: 0.47 h (≈ 1.9 min/epoch) of the 6 h budget.

**Reading:**
- *Under-trained:* `cyc` and val HR MAE were both still falling at the last epoch, and the best epoch is the last one. Only 8 % of the time budget was used, so a longer run is affordable.
- *Discriminators too strong:* the frequency discriminator's loss `d_f` collapsed to ≈ 0.0005 (it spots every fake), and the time discriminator's `d_t` fell steadily while the generator's `adv_t` rose. When the detectives always win, the forger gets weak feedback. Candidate remedies for run 2: lower β (frequency weight) or train longer with the same settings and compare.
- Val HR MAE 22.7 bpm is only meaningful next to the PPG baseline on the same windows: see notebook 04.

### E1 run 1 · Validation results (notebook 04)

**Source:** `notebooks/04_evaluate_e1.ipynb`, checkpoint `ckpt/e1/best.pt` (epoch 15). Validation people only; test people untouched. Saved on Drive in `MyDrive/ppg2ecg/results/e1_run1/`.

**Table 4 · Heart-rate error (MAE, bpm; lower is better)**

| HR stretch | Hospital val: generated ECG | Hospital val: PPG | Wrist val: generated ECG | Wrist val: PPG |
|---:|---:|---:|---:|---:|
| 4 s | 22.79 | **12.00** | 27.91 | **16.74** |
| 8 s | 15.02 | **7.79** | 19.04 | **12.79** |
| 16 s | 4.79 | **3.03** | 11.61 | **11.29** |

Verdict (generated beats PPG): **False** at every length, hospital and wrist. Hard bar not yet met (expected for E1).

**Table 5 · Wrist val by activity, 8 s stretches (MAE, bpm)**

| Activity | Generated ECG | PPG |
|---|---:|---:|
| cycling | 9.8 | 6.4 |
| driving | 26.1 | 16.6 |
| lunch | 27.7 | 18.0 |
| sitting | 35.3 | 33.5 |
| stairs | 20.4 | 16.0 |
| table_soccer | 36.1 | 17.1 |
| transient | 24.4 | 16.8 |
| walking | 22.2 | 11.6 |
| working | 20.6 | 18.5 |
| wesad_amusement | 8.6 | 3.1 |
| wesad_baseline | 9.0 | 3.6 |
| wesad_meditation | 6.2 | 2.7 |
| wesad_stress | 11.9 | 11.2 |

![E1 run 1, WESAD val: real vs generated ECG](figures/e1r1_overlay_wesad_val.png)

**Reading:**
- **The main problem is E1 itself, not the wrist yet.** Even on hospital data (the kind it trained on) the generated ECG's HR error is about twice the PPG's. The extra loss on the wrist is smaller (8 s: 15.0 → 19.0). So run 2 must first make E1 good on hospital data.
- **Longer stretches help a lot.** Hospital 4 s → 16 s: 22.8 → 4.8 bpm. At 16 s on the wrist it is almost a tie (11.6 vs 11.3). Short windows have only ~4–5 beats, so one missed beat changes HR a lot.
- **What the overlay shows** (three WESAD val windows, picked by waveform error RMSE):
  - *"best"*: the generated ECG is almost **flat, with no spikes**. Its RMSE is low only because a flat line is close to a mostly flat ECG. **RMSE alone is a misleading score**; HR error is the right one.
  - *"median"*: one generated spike per real beat, at the right rate, but all about **0.24 s early**. HR is unaffected by a constant shift, but this must be checked before paired training (E2/lever 2), where it would matter.
  - *"worst"*: spikes too small to be detected as beats, plus extra bumps.
  - So HR errors come from **missing or weak spikes**: the beat detector skips them, and HR comes out wrong.
- **Activity:** generated ECG loses everywhere; the gap is largest with arm movement (table soccer, walking). The PPG is very good on calm WESAD people (2.7–3.6 bpm).

**To check later:**
- DaLiA *sitting*: the PPG's error (33.5 bpm) is the worst of all activities, though sitting is the calmest. Only 2 val people, so possibly one bad recording; look at those windows.
- The 0.24 s early spikes: check the wrist PPG–ECG alignment from prep against the hospital one.

**Decision for E1 run 2:** change one thing: **train longer** (40 epochs instead of 15, decay from epoch 25, stop early after 10 epochs without improvement). Same model and loss weights, so any change is due to training length. Optional parallel run (second team member's Colab account): `e1_run2b` = the same plus frequency weight β 1 → 0.3, to test the "discriminators too strong" reading.

### E1 run 2 · Longer training (notebook 05)

**Source:** `notebooks/05_e1_run2.ipynb`, config `configs/e1_run2.yaml` (as run 1 but up to 40 epochs, decay from 25, patience 10). Checkpoint `ckpt/e1_run2/best.pt`. Validation people only. (Training log table: still to add.)

**Table 6 · Run 2 vs run 1, HR MAE (bpm)**

| HR stretch | Hospital: run 1 | Hospital: **run 2** | Hospital: PPG | Wrist: run 1 | Wrist: **run 2** | Wrist: PPG |
|---:|---:|---:|---:|---:|---:|---:|
| 4 s | 22.79 | **21.84** | 12.00 | 27.91 | 29.71 | 16.74 |
| 8 s | 15.02 | **12.55** | 7.79 | 19.04 | 20.48 | 12.79 |
| 16 s | 4.79 | **3.96** | 3.03 | 11.61 | 12.53 | 11.29 |

Verdict: still **False** everywhere.

![E1 run 2, WESAD val: real vs generated ECG](figures/e1r2_overlay_wesad_val.png)

**Reading:**
- **Hospital scores are lower at every length** (at 16 s: 3.96 vs the PPG's 3.03). This is one run of each, and run 2b below shows that repeats of the same settings differ, so treat it as "probably a little better", not proven.
- **Wrist scores are slightly higher (worse).** One possible explanation is that longer hospital training specialises the model in hospital pulses (the *domain gap*), but a change of 1-2 bpm between single runs could also be chance. What is clear: more hospital training did not help the wrist.
- **Overlay:** in the median window the spikes sit close to the real beats, but many are small, and one window is almost flat. The windows differ from run 1's picture, so this does **not** show that run 1's 0.24 s early shift is fixed; still to check.
- **Decision:** stop tuning E1. Its job is to be a good hospital starting point, and run 2 is the best one on hospital val, so **run 2 becomes the fixed E1** for the rest of the project. (If the optional run 2b scores lower on hospital val, it replaces run 2; decided on hospital val only.) Next: E2, fine-tuning E1 on the wrist training people.

### E1 run 2b · Lower frequency weight (β 1 → 0.3), trained twice

**Source:** `notebooks/05_e1_run2.ipynb` with `RUN = 'e1_run2b'`, config `configs/e1_run2b.yaml`. `log.csv` contains **two complete trainings**, one after the other. Both stopped early, 10 epochs after their best one. Why a second one started from scratch is not known. Validation = hospital val people, the training script's own HR measure.

| | Epochs run | Best epoch | Best val HR MAE (bpm) | Val HR MAE range, epochs 5 to end | Final d_f |
|---|---:|---:|---:|---:|---:|
| First training | 16 | 6 | 22.14 | 22.14–25.39 | 0.0018 |
| Second training | 21 | 11 | 22.34 | 22.34–29.13 | 0.1798 (0.0018 the epoch before) |
| *E1 run 1, for comparison (β = 1)* | 15 | 15 | 22.65 | 22.65–29.04 | 0.0005 |

**Which weights we have:** `ckpt/e1_run2b/best.pt` is the **second** training's epoch 11 (22.34). A fresh start overwrites `best.pt` after its first epoch, so the first training's 22.14 weights are gone.

**Reading:**
- **No clear benefit from lower β.** 22.1 and 22.3 vs 22.65 in run 1 is smaller than the jumps between neighbouring epochs (often 2–5 bpm).
- **It did not test "the detectives are too strong" well.** β only scales how much the *generator* listens to the frequency discriminator; it does not weaken the discriminator itself. `d_f` still fell to about 0.002.
- **A useful accident: a measure of run-to-run noise.** The same config and seed gave different curves (GPU training is not exactly repeatable). Differences of about 1 bpm between single runs should not be called improvements.
- **Hospital-only unpaired training seems to have levelled off** at about 22 bpm on this measure: `cyc` kept falling (to 0.07–0.08) while HR error did not.
- **Decision:** keep run 2 as the fixed E1. Its hospital val 4 s error is 21.84 (notebook 05 evaluation); 2b's is 22.34 by the training script's measure. That is a tie within noise, so there is no reason to switch.

### Run 2's checkpoint was overwritten; E1 is now run 2b (2026-12-10)

Re-running the notebook 05 evaluation with `RUN = 'e1_run2'` gave a generated-ECG HR error of 72.59 / 73.04 / 68.61 bpm on hospital val and 58.39 / 55.03 / 51.19 on wrist val (4 / 8 / 16 s), far from Table 6 (21.84 / 12.55 / 3.96 and 29.71 / 20.48 / 12.53). The PPG columns are identical, so the data did not change; the model weights did. **These numbers are not a result of run 2 or run 2b and must not go in the report.**

- **Confirmed:** `ckpt/e1_run2/best.pt` is now "run e1_run2, epoch 1, hospital val HR MAE 72.59", the same 72.59 as the evaluation. So run 2 was started again from scratch and its first epoch replaced the good weights on Drive.
- **Fix:** `scripts/train.py` now refuses a fresh start when the Drive folder already holds a run. `scripts/check_checkpoints.py` shows what each saved checkpoint really is.
- **Decision: `e1_run2b` is the fixed E1** (β 0.3, second training, epoch 11, hospital val 4 s error 22.34). Run 2 was only 0.5 bpm better, a tie within noise. This replaces the earlier decisions above that name run 2. E2 had not been started, so no E2 result is affected.
- **For the report:** Table 6 stays valid as a record of run 2 (measured before the overwrite), but run 2's weights no longer exist, so it can't be evaluated further. One side effect: E1 uses β 0.3 and E2 uses β 1.

### E1 run 2b · Validation results (notebook 06, Step 6)

**Source:** `notebooks/06_e2_finetune_wrist.ipynb`, Step 6, checkpoint `ckpt/e1_run2b/best.pt` (second training, epoch 11). First full evaluation of the fixed E1. Saved on Drive in `MyDrive/ppg2ecg/results/e1_run2b/`.

**Table 7 · E1 run 2b, HR MAE (bpm)**

| HR stretch | Hospital val: generated ECG | Hospital val: PPG | Wrist val: generated ECG | Wrist val: PPG |
|---:|---:|---:|---:|---:|
| 4 s | 22.26 | **12.00** | 30.61 | **16.74** |
| 8 s | 14.05 | **7.79** | 21.36 | **12.79** |
| 16 s | 4.43 | **3.03** | 12.67 | **11.29** |

Windows: hospital 4,261 / 2,124 / 258 (4 / 8 / 16 s); wrist 7,039 / 3,519 / 1,758. Verdict **False** everywhere. Generated-ECG failure rate on wrist val at 4 s: 1.2 % (PPG 1.0 %).

- Hospital: between run 1 and run 2 (Tables 4 and 6), as expected for a tie. Wrist: the worst of the three E1 runs (30.6 vs 27.9 and 29.7 at 4 s), so E1 is the weakest wrist starting point we had. This does not change the decision: E1 is chosen on hospital val only.

### E2 · Fine-tune E1 (run 2b) on wrist training people (notebook 06)

**Source:** `notebooks/06_e2_finetune_wrist.ipynb`, config `configs/e2.yaml` (8 epochs, lr 1e-4, decay from epoch 4, β = 1, unpaired), started from `ckpt/e1_run2b/best.pt` (log confirms `initialised weights from .../e1_run2b/best.pt`). Validation = wrist val people (2 DaLiA, 2 WESAD). Checkpoint `ckpt/e2/best.pt` = epoch 7. Results in `MyDrive/ppg2ecg/results/e2/`.

**Training log** (`val_hr_mae` = training script's wrist val 4 s measure)

| Epoch | cyc | adv_t | d_t | d_f | val HR MAE | Failure rate |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.1163 | 1.795 | 0.081 | 0.0090 | 29.50 | 0.0020 |
| 2 | 0.1064 | 1.669 | 0.134 | 0.0170 | 24.93 | 0.0013 |
| 3 | 0.0995 | 1.735 | 0.094 | 0.0019 | 25.50 | 0.0014 |
| 4 | 0.0952 | 1.741 | 0.091 | 0.0020 | 25.40 | 0.0013 |
| 5 | 0.0943 | 1.769 | 0.083 | 0.0019 | 24.98 | 0.0009 |
| 6 | 0.0815 | 1.775 | 0.076 | 0.0004 | 25.99 | 0.0010 |
| **7** | 0.0720 | 1.799 | 0.059 | 0.0003 | **24.48** | 0.0004 |
| 8 | 0.0682 | 1.774 | 0.061 | 0.0002 | 25.21 | 0.0007 |

Wall time 0.29 h (≈ 2.2 min/epoch).

**Table 8 · Wrist val, HR MAE (bpm): E1 vs E2 vs PPG**

| HR stretch | E1 (run 2b) | **E2** | PPG | E2 beats PPG? |
|---:|---:|---:|---:|---|
| 4 s | 30.61 | **24.61** | 16.74 | no (+7.9) |
| 8 s | 21.36 | **16.97** | 12.79 | no (+4.2) |
| 16 s | 12.67 | **10.88** | 11.29 | **yes (−0.41)** |

Verdict (`summary.json`): `{'4': False, '8': False, '16': True}`. Generated-ECG failure rate 0.04 % at 4 s, 0 at 8 and 16 s (E1: 1.2 %, 0.2 %, 0).

![E2, WESAD val: real vs generated ECG](figures/e2_overlay_wesad_val.png)

**Reading:**
- **Fine-tuning works.** At every length E2 is clearly better than the E1 it started from (4 s: 30.6 → 24.6; 8 s: 21.4 → 17.0; 16 s: 12.7 → 10.9). These are 4–6 bpm gains, much larger than the ~1 bpm run-to-run noise. Almost all of it came in the first 2 epochs; after that val HR MAE only moved between 24.5 and 26.0.
- **First pass of the hard bar, at 16 s, on validation.** The margin is small (0.41 bpm, 1,758 windows from only 4 people), so it is a pass to confirm, not a settled result. At 4 and 8 s the PPG is still far ahead.
- **The overlay has changed in kind.** E1 run 1 gave flat or weak spikes. E2 gives **one strong spike per real beat at the right rate** (median and worst windows). What is wrong now is **timing and level**: the generated beats are shifted by a fixed amount (roughly a quarter to a third of a beat) and the generated trace sits 0.3–0.6 lower than the real one. Neither changes HR, but both make RMSE high, which is why the "worst" window by RMSE is still a good window for HR. The "best" window by RMSE has some spikes that don't line up with real beats.
- **Why a fixed shift:** windows are aligned per record during prep (`align.py`), so the data has the timing. The unpaired loss never tells the model *when* a beat should be, only what an ECG looks like. The paired loss (lever 2) is the lever that teaches timing.
- **The frequency discriminator collapsed again** (`d_f` 0.009 → 0.0002), as in E1 run 1 (E2 uses β = 1).

**Table 9 · E2 per person, wrist val, HR MAE (bpm)** (`results/e2/wrist_val/hr_per_subject.csv`)

| Person | 4 s gen | 4 s PPG | 8 s gen | 8 s PPG | 16 s gen | 16 s PPG |
|---|---:|---:|---:|---:|---:|---:|
| dalia_S1 | 29.93 | **20.98** | 21.27 | **16.29** | 14.01 | **13.66** |
| dalia_S12 | 32.32 | **23.84** | 23.96 | **19.11** | **16.52** | 18.69 |
| wesad_S10 | 13.75 | **8.15** | 8.10 | **5.16** | 4.11 | **3.90** |
| wesad_S14 | 15.53 | **8.09** | 8.61 | **5.50** | 4.35 | **4.12** |

**Table 10 · E2 by activity, wrist val, 8 s stretches (MAE, bpm)** (E1 run 1 from Table 5 for reference; run 2b's activity table was not printed)

| Activity | E1 run 1 gen | **E2 gen** | PPG |
|---|---:|---:|---:|
| cycling | 9.8 | 6.7 | **6.4** |
| driving | 26.1 | 22.2 | **16.6** |
| lunch | 27.7 | 23.5 | **18.0** |
| sitting | 35.3 | **33.0** | 33.5 |
| stairs | 20.4 | 19.5 | **16.0** |
| table_soccer | 36.1 | 31.5 | **17.1** |
| transient | 24.4 | 22.2 | **16.8** |
| walking | 22.2 | 21.8 | **11.6** |
| working | 20.6 | 20.9 | **18.5** |
| wesad_amusement | 8.6 | 7.2 | **3.1** |
| wesad_baseline | 9.0 | 8.9 | **3.6** |
| wesad_meditation | 6.2 | 6.3 | **2.7** |
| wesad_stress | 11.9 | **8.6** | 11.2 |

**Reading (per person and activity):**
- **The 16 s pass comes from one person.** Only dalia_S12 is better with the generated ECG (16.52 vs 18.69). The other three lose narrowly at 16 s (by 0.21–0.35 bpm). The overall pass happens because S12's large win outweighs three small losses, so the result depends heavily on who is in the val set. It is not yet a robust pass, and the 6 test people may go either way.
- **At 16 s it is close for everyone** (within 0.4 bpm for three people, a win for the fourth). At 4 and 8 s the PPG wins for every person.
- **The generated ECG helps where the PPG struggles and hurts where the PPG is easy.** It wins on WESAD stress (8.6 vs 11.2) and ties on sitting (the PPG's worst activity). It loses most on calm WESAD (baseline, meditation, amusement: about 7–9 vs about 3) and on arm movement (table soccer, walking).
- **Arm movement is still the biggest gap** (table soccer 31.5 vs 17.1, walking 21.8 vs 11.6). That is lever 3's target (motion augmentation), not lever 2's.
- Compared with E1 run 1, E2 is better or equal on 11 of 13 activities.

**Decision:**
- **Lever 1 (longer HR window):** 16 s is the best length for generated-ECG HR on wrist val, so 16 s is the chosen window length. No GPU needed.
- **Next: lever 2, paired L1 loss**, started from the same `e1_run2b/best.pt`. It targets exactly what the overlay shows (beat timing) and should widen the 16 s margin and narrow the 4–8 s gap. Keep it only if wrist val generated-ECG HR MAE goes down.

### Lever 2 · E2 + paired L1 loss (notebook 07)

**Source:** `notebooks/07_l2_paired.ipynb`, config `configs/l2_paired.yaml` (= `e2.yaml` with `paired: true`, `loss.paired: 10.0`), started from `ckpt/e1_run2b/best.pt` like E2. Checkpoint `ckpt/l2_paired/best.pt` = epoch 8. Results in `MyDrive/ppg2ecg/results/l2_paired/`. (The Step 4 output also shows a `--resume` started after training had finished; it did nothing, since all 8 epochs were done.)

**Training log**

| Epoch | paired_l1 | cyc | adv_t | d_t | d_f | val HR MAE | Failure rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.2636 | 0.1150 | 1.799 | 0.080 | 0.0089 | 25.57 | 0.0018 |
| 2 | 0.2591 | 0.1038 | 1.752 | 0.094 | 0.0243 | 27.64 | 0.0010 |
| 3 | 0.2609 | 0.0960 | 1.772 | 0.084 | 0.0021 | 24.87 | 0.0013 |
| 4 | 0.2610 | 0.0951 | 1.688 | 0.132 | 0.0019 | 27.95 | 0.0010 |
| 5 | 0.2657 | 0.0886 | 1.691 | 0.107 | 0.0019 | 26.43 | 0.0009 |
| 6 | 0.2636 | 0.0789 | 1.809 | 0.065 | 0.0004 | 25.13 | 0.0017 |
| 7 | 0.2638 | 0.0707 | 1.812 | 0.057 | 0.0003 | 26.02 | 0.0011 |
| **8** | 0.2664 | 0.0678 | 1.779 | 0.060 | 0.0002 | **24.84** | 0.0006 |

Wall time 0.29 h.

**Table 11 · Wrist val, HR MAE (bpm): E2 vs lever 2 vs PPG**

| HR stretch | E2 | **Lever 2** | PPG |
|---:|---:|---:|---:|
| 4 s | **24.61** | 24.95 | 16.74 |
| 8 s | 16.97 | **16.69** | 12.79 |
| 16 s | 10.88 | **9.73** | 11.29 |

Verdict: `{'4': False, '8': False, '16': True}` (same as E2; the 16 s margin grows from 0.41 to 1.56 bpm).

**Table 12 · Per person, 16 s (bpm)**

| Person | E2 | Lever 2 | PPG | Lever 2 vs PPG |
|---|---:|---:|---:|---|
| dalia_S1 | 14.01 | 12.48 | 13.66 | **wins** (was losing) |
| dalia_S12 | 16.52 | 14.43 | 18.69 | **wins** |
| wesad_S10 | 4.11 | 4.02 | 3.90 | loses by 0.12 |
| wesad_S14 | 4.35 | 4.09 | 4.12 | tie (wins by 0.03) |

At 4 and 8 s the PPG still wins for every person (full table in notebook 07, Step 7).

**Table 13 · By activity, 8 s (bpm)**

| Activity | E2 | Lever 2 | PPG |
|---|---:|---:|---:|
| cycling | 6.7 | **6.2** | 6.4 |
| driving | 22.2 | 23.1 | **16.6** |
| lunch | 23.5 | 23.8 | **18.0** |
| sitting | **33.0** | 37.1 | 33.5 |
| stairs | 19.5 | 19.2 | **16.0** |
| table_soccer | 31.5 | 25.9 | **17.1** |
| transient | 22.2 | 21.5 | **16.8** |
| walking | 21.8 | 21.4 | **11.6** |
| working | 20.9 | 19.4 | **18.5** |
| wesad_amusement | 7.2 | 6.9 | **3.1** |
| wesad_baseline | 8.9 | 8.6 | **3.6** |
| wesad_meditation | 6.3 | 5.6 | **2.7** |
| wesad_stress | 8.6 | **8.4** | 11.2 |

![Lever 2, WESAD val: real vs generated ECG](figures/l2_overlay_wesad_val.png)

**Reading:**
- **At 16 s (the length chosen by lever 1) lever 2 is better: 10.88 → 9.73**, and better for **all four people**. The pass now holds for 3 of 4 people (one of them a tie) instead of 1 of 4. At 4 and 8 s the change is within noise (+0.3 and −0.3).
- **But the paired loss itself was not learned.** `paired_l1` stayed flat (0.264 → 0.266) for all 8 epochs, and the overlay looks almost the same as E2's: same constant time shift (generated spikes about 0.2 s before the real ones), same lower baseline. Even a constant offset, the easiest thing an L1 loss can fix, was not corrected. So the timing problem lever 2 was meant to fix is **not fixed**, and the 16 s gain is not explained by it.
- **Likely reason: weight 10 is too small next to the other losses.** Per step the generator's loss is roughly 3 × 1.8 (adversarial) + 30 × 0.08 (cycle) + 10 × 0.26 (paired) ≈ 5.4 + 2.4 + 2.6, so the paired term is the smallest part, and the adversarial and cycle terms keep pulling the same way they did in E2. (The code was checked: lever 2 really uses the paired windows, `PairedWindows`, the same PPG and ECG moment.)
- **Activity:** table soccer improves a lot (31.5 → 25.9), sitting gets worse (33.0 → 37.1). Both are DaLiA; with 2 people per dataset these swings are within what a single run can do.
- How sure: one run each. The 16 s gain (1.15 bpm) is about the size of run-to-run noise, but it goes the same way for all four people, which makes chance less likely.

**Decision:**
- By the C7 rule (keep if wrist-val gen-ECG HR MAE at the chosen length goes down), **lever 2 is kept**: it is the best model so far (16 s: 9.73 vs PPG 11.29).
- Because the paired loss did not take effect, test a **stronger paired weight** before moving on (lever 2b: `loss.paired` 10 → 50, everything else the same). Success = `paired_l1` falls and the overlay spikes move onto the real beats. If it doesn't help, keep lever 2 and go to lever 3 (motion augmentation), which targets the biggest remaining gap (table soccer, walking).

### Lever 2b · Paired weight 10 → 50 (notebook 08): rejected

**Source:** `notebooks/08_l2b_paired50.ipynb`, config `configs/l2b_paired50.yaml` (= `l2_paired.yaml` with `loss.paired: 50.0`), started from `ckpt/e1_run2b/best.pt`. Checkpoint `ckpt/l2b_paired50/best.pt` = **epoch 1**. Results in `MyDrive/ppg2ecg/results/l2b_paired50/`.

**Training log**

| Epoch | paired_l1 | cyc | adv_t | d_t | d_f | val HR MAE | Failure rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 0.2349 | 0.1203 | 1.857 | 0.064 | 0.0094 | **30.65** | 0.0105 |
| 2 | 0.2291 | 0.1042 | 1.843 | 0.062 | 0.0322 | 34.33 | 0.0168 |
| 3 | 0.2203 | 0.0945 | 1.915 | 0.032 | 0.0028 | 42.30 | 0.0200 |
| 4 | 0.2097 | 0.0889 | 1.969 | 0.013 | 0.0021 | 69.77 | 0.0125 |
| 5 | 0.2125 | 0.0864 | 1.832 | 0.106 | 0.0017 | 50.31 | 0.0085 |
| 6 | 0.2317 | 0.0796 | 1.661 | 0.122 | 0.0003 | 46.51 | 0.0048 |
| 7 | 0.2183 | 0.0686 | 1.883 | 0.037 | 0.0003 | 78.69 | 0.0031 |
| 8 | 0.2092 | 0.0573 | 1.944 | 0.017 | 0.0002 | 90.17 | 0.0018 |

**Table 14 · Wrist val, HR MAE (bpm)**

| HR stretch | E2 | Lever 2 (w 10) | Lever 2b (w 50) | PPG |
|---:|---:|---:|---:|---:|
| 4 s | 24.61 | 24.95 | 30.70 | **16.74** |
| 8 s | 16.97 | 16.69 | 21.58 | **12.79** |
| 16 s | 10.88 | **9.73** | 12.88 | 11.29 |

Verdict `{'4': False, '8': False, '16': False}`. Worse than lever 2 for every person at every length (16 s: S1 16.73, S12 18.29, S10 4.99, S14 6.58).

![Lever 2b, WESAD val: real vs generated ECG](figures/l2b_overlay_wesad_val.png)

**Reading:**
- **The paired loss now did take effect, and it made HR worse.** `paired_l1` fell (0.235 → 0.209), but val HR MAE rose from 30.7 to 90.2 bpm. The epochs with the lowest `paired_l1` (4 and 8) are the ones with the worst HR. The best checkpoint is epoch 1, i.e. after one epoch it was already worse than E2.
- **Why: plain L1 rewards leaving beats out.** A spike drawn in slightly the wrong place is punished twice (missing where the real one is, extra where the fake one is); drawing no spike is punished only once. So the cheapest answer to "match the real ECG point by point" is a flatter trace. The overlay shows exactly that: in the "best" and "worst" windows most beats are missing or tiny, which the beat detector cannot count. This is the blur risk named before the run, and the same "flat line has low RMSE" trap seen in E1 run 1.
- **The time shift is not worth chasing for this project.** HR only depends on the spacing between beats, not on where they sit, so a constant shift costs nothing for the hard bar. Lever 2's useful effect, if any, was a mild nudge, not a timing fix.

**Decision:**
- **Lever 2b is rejected.** Lever 2 (paired weight 10) stays the best model: 16 s 9.73 vs PPG 11.29.
- No further paired-weight tuning: weight 10 barely acts, weight 50 removes beats. A loss that teaches timing without punishing spikes (for example one that tolerates small shifts) would be a new idea outside the planned levers, and timing doesn't affect HR anyway.
- **Next:** lever 4 (accelerometer gating, no GPU: read `low_motion.csv` from lever 2's results), then lever 5 (lever 2's config trained for 16 epochs, about 40 min) or lever 3 (motion augmentation, about 8–10 h of GPU).

### Lever 5 · Lever 2 trained longer, 8 → 16 epochs (notebook 09): kept, new best model

**Source:** `notebooks/09_l5_long.ipynb`, config `configs/l5_long.yaml` (= `l2_paired.yaml` with `epochs: 16`, `decay_start_epoch: 8`, no early stopping), started from `ckpt/e1_run2b/best.pt`. Checkpoint `ckpt/l5_long/best.pt` = epoch 16 (confirmed, see the warning below). Results in `MyDrive/ppg2ecg/results/l5_long/`.

**Training log** (first training, epochs 1–16)

| Epoch | paired_l1 | cyc | adv_t | d_t | d_f | val HR MAE | Failure rate | Hours |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.2625 | 0.1170 | 1.798 | 0.087 | 0.0091 | 27.43 | 0.0016 | 0.037 |
| 2 | 0.2592 | 0.1080 | 1.760 | 0.085 | 0.0299 | 28.10 | 0.0030 | 0.072 |
| 3 | 0.2611 | 0.1000 | 1.736 | 0.101 | 0.0020 | 24.29 | 0.0021 | 0.106 |
| 4 | 0.2619 | 0.0973 | 1.806 | 0.069 | 0.0018 | 27.37 | 0.0016 | 0.141 |
| 5 | 0.2617 | 0.0908 | 1.757 | 0.091 | 0.0016 | 26.69 | 0.0018 | 0.176 |
| 6 | 0.2617 | 0.0888 | 1.675 | 0.136 | 0.0014 | 25.10 | 0.0010 | 0.211 |
| 7 | 0.2656 | 0.0882 | 1.686 | 0.111 | 0.0015 | 24.29 | 0.0007 | 0.248 |
| 8 | 0.2634 | 0.0846 | 1.801 | 0.072 | 0.0014 | 23.59 | 0.0013 | 0.284 |
| 9 | 0.2638 | 0.0840 | 1.794 | 0.077 | 0.0014 | 23.34 | 0.0009 | 0.319 |
| 10 | 0.2620 | 0.0766 | 1.843 | 0.054 | 0.0004 | 23.86 | 0.0017 | 0.354 |
| 11 | 0.2624 | 0.0709 | 1.830 | 0.060 | 0.0003 | 24.87 | 0.0014 | 0.390 |
| 12 | 0.2626 | 0.0682 | 1.825 | 0.059 | 0.0001 | 22.62 | 0.0014 | 0.424 |
| 13 | 0.2631 | 0.0641 | 1.839 | 0.051 | 0.0001 | 23.24 | 0.0016 | 0.464 |
| 14 | 0.2634 | 0.0601 | 1.851 | 0.045 | 0.0001 | 22.33 | 0.0018 | 0.498 |
| 15 | 0.2646 | 0.0585 | 1.821 | 0.049 | 0.0001 | 23.70 | 0.0010 | 0.539 |
| **16** | 0.2655 | 0.0577 | 1.797 | 0.052 | 0.0001 | **22.08** | 0.0016 | 0.605 |

**Warning, two trainings at once:** `log.csv` has one more row after epoch 16: "epoch 15, val 22.58, 0.570 h". A second training (a `--resume`, most likely Step 5 run while the first was still going) restarted from the epoch 14 save and ran alongside the first, sharing the GPU (epochs 15–16 took about 0.07 h instead of 0.035 h) and the same checkpoint folder. The first training's rows 1–16 are complete and consistent. The Step 6 evaluation (4 s: 22.14) matches the first training's epoch 16 (22.08), as the earlier runs' evaluations matched their best epochs, **Confirmed** with `scripts/check_checkpoints.py`: `best.pt` = run l5_long, epoch 16/16, best val 22.08, i.e. the first training's epoch 16, the model evaluated above. `last.pt` = the second training's epoch 15 (best val 22.33); that training logged no epoch 16, so it most likely ended with the session. Nothing resumes from `last.pt`, so this doesn't affect the results. **Fix:** `scripts/train.py` now refuses to start a second training in the same checkpoint folder (`src/ppg2ecg/runlock.py`), and Step 5 in notebooks 05–09 says to run it only after training has stopped.

**Table 15 · Wrist val, HR MAE (bpm)**

| HR stretch | E2 | Lever 2 (8 ep.) | **Lever 5 (16 ep.)** | PPG |
|---:|---:|---:|---:|---:|
| 4 s | 24.61 | 24.95 | **22.14** | 16.74 |
| 8 s | 16.97 | 16.69 | **15.32** | 12.79 |
| 16 s | 10.88 | 9.73 | **9.13** | 11.29 |

Verdict `{'4': False, '8': False, '16': True}`; the 16 s margin over the PPG is now **2.16 bpm** (E2 0.41, lever 2 1.56).

**Table 16 · Per person (bpm)**

| Person | 4 s L5 | 4 s PPG | 8 s L5 | 8 s PPG | 16 s E2 | 16 s L2 | **16 s L5** | 16 s PPG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dalia_S1 | 27.04 | 20.98 | 20.10 | 16.29 | 14.01 | 12.48 | **12.08** | 13.66 |
| dalia_S12 | 29.37 | 23.84 | 20.96 | 19.11 | 16.52 | 14.43 | **13.05** | 18.69 |
| wesad_S10 | 12.80 | 8.15 | 7.07 | 5.16 | 4.11 | 4.02 | **3.89** | 3.90 |
| wesad_S14 | 12.90 | 8.09 | 7.50 | 5.50 | 4.35 | 4.09 | **3.82** | 4.12 |

**Table 17 · By activity, 8 s (bpm)**

| Activity | E2 | Lever 2 | **Lever 5** | PPG |
|---|---:|---:|---:|---:|
| cycling | 6.7 | 6.2 | **4.8** | 6.4 |
| driving | 22.2 | 23.1 | 20.7 | **16.6** |
| lunch | 23.5 | 23.8 | 22.8 | **18.0** |
| sitting | 33.0 | 37.1 | **33.1** | 33.5 |
| stairs | 19.5 | 19.2 | 18.3 | **16.0** |
| table_soccer | 31.5 | 25.9 | 28.1 | **17.1** |
| transient | 22.2 | 21.5 | 19.4 | **16.8** |
| walking | 21.8 | 21.4 | 17.8 | **11.6** |
| working | 20.9 | 19.4 | **17.7** | 18.5 |
| wesad_amusement | 7.2 | 6.9 | 5.5 | **3.1** |
| wesad_baseline | 8.9 | 8.6 | 6.4 | **3.6** |
| wesad_meditation | 6.3 | 5.6 | 4.3 | **2.7** |
| wesad_stress | 8.6 | 8.4 | 10.2 | 11.2 |

![Lever 5, WESAD val: real vs generated ECG](figures/l5_overlay_wesad_val.png)
![Lever 5, DaLiA val: real vs generated ECG](figures/l5_overlay_dalia_val.png)

**Reading:**
- **Longer training helped, at every length.** 4 s: 24.95 → 22.14, 8 s: 16.69 → 15.32, 16 s: 9.73 → 9.13 (vs lever 2). The 4 s and 8 s gains (2.8 and 1.4 bpm) are larger than run-to-run noise, and **every person improved at every length**.
- **The 16 s pass now holds for all four people** (wesad_S10 by only 0.01, a tie). With E2 it held for 1 of 4, with lever 2 for 3 of 4 (one tie).
- **Most of the gain came while the learning rate was shrinking** (epochs 9–16: val went from about 24 to 22). The best epoch is again the last one, so training may still not be finished.
- **Still losing at 4 and 8 s, for every person.** At 8 s the generated ECG now beats the PPG on 4 of 13 activities (cycling, sitting, working, stress). Calm WESAD improved a lot (baseline 8.6 → 6.4) but the PPG is still better there. Arm movement remains the largest gap (table soccer 28.1 vs 17.1, walking 17.8 vs 11.6).
- **Overlays:** WESAD looks like lever 2 (right rhythm, constant shift, line too low; doesn't affect HR). DaLiA "median" spikes now sit close to the real beats. DaLiA "worst" (dalia_S12) is a window where the generated ECG is just noise, with no clear beats: probably heavy motion.
- `paired_l1` stayed flat at about 0.26 as in lever 2; `cyc` kept falling (0.117 → 0.058); `d_f` collapsed to 0.0001.
- **Caution, choosing on validation:** we have now picked between several models using the same 4 val people. The more we choose this way, the more the val numbers flatter the chosen model. The one-time test run (C8) is the honest check.

**Decision:** **lever 5 is kept; it is the new best model** (16 s: 9.13 vs PPG 11.29, all 4 val people). Since the best epoch was again the last, a longer run (e.g. 32 epochs, about 1.2 h) is a cheap next step, before the much more expensive lever 3 (motion augmentation).

### Lever 5b · 32 epochs (notebook 10): kept, new best model

**Source:** `notebooks/10_l5b_long32.ipynb`, config `configs/l5b_long32.yaml` (= `l5_long.yaml` with `epochs: 32`, `decay_start_epoch: 16`), started from `ckpt/e1_run2b/best.pt`. One training, resumed once after epoch 17 (session ended); the log has one row per epoch, no overlap. Checkpoint `ckpt/l5b_long32/best.pt` = **epoch 15**. Results in `MyDrive/ppg2ecg/results/l5b_long32/`.

**Training log, val HR MAE (4 s) by epoch**

| Epochs | 1–4 | 5–8 | 9–12 | 13–16 | 17–20 | 21–24 | 25–28 | 29–32 |
|---|---|---|---|---|---|---|---|---|
| val HR MAE | 26.08 25.74 25.59 26.21 | 24.49 24.47 24.65 23.53 | 25.53 24.33 26.99 22.62 | 23.19 21.61 **21.19** 21.90 | 22.04 24.70 25.57 22.40 | 23.12 23.67 23.32 24.43 | 23.29 23.16 23.42 23.19 | 23.70 23.38 23.39 23.38 |

`paired_l1` flat at 0.26–0.27; `cyc` 0.115 → 0.054; `d_f` 0.017 → 0.0001; failure rate ≤ 0.4 %. Wall time 1.20 h.

**Table 18 · Wrist val, HR MAE (bpm)**

| HR stretch | Lever 2 (8 ep.) | Lever 5 (16 ep.) | **Lever 5b (32 ep.)** | PPG |
|---:|---:|---:|---:|---:|
| 4 s | 24.95 | 22.14 | **21.23** | 16.74 |
| 8 s | 16.69 | 15.32 | **14.07** | 12.79 |
| 16 s | 9.73 | 9.13 | **8.50** | 11.29 |

Verdict `{'4': False, '8': False, '16': True}`; 16 s margin over the PPG **2.79 bpm**.

**Table 19 · Per person (bpm)**

| Person | 4 s L5b | 4 s PPG | 8 s L5b | 8 s PPG | 16 s L5 | **16 s L5b** | 16 s PPG |
|---|---:|---:|---:|---:|---:|---:|---:|
| dalia_S1 | 26.35 | 20.98 | 18.49 | 16.29 | 12.08 | **11.21** | 13.66 |
| dalia_S12 | 27.69 | 23.84 | **18.85** | 19.11 | 13.05 | **12.03** | 18.69 |
| wesad_S10 | 11.69 | 8.15 | 6.87 | 5.16 | 3.89 | **3.75** | 3.90 |
| wesad_S14 | 12.96 | 8.09 | 7.02 | 5.50 | 3.82 | **3.63** | 4.12 |

**Table 20 · By activity, 8 s (bpm)**

| Activity | Lever 2 | Lever 5 | **Lever 5b** | PPG |
|---|---:|---:|---:|---:|
| cycling | 6.2 | 4.8 | **5.2** | 6.4 |
| driving | 23.1 | 20.7 | 16.6 | 16.6 |
| lunch | 23.8 | 22.8 | 19.6 | **18.0** |
| sitting | 37.1 | 33.1 | **31.5** | 33.5 |
| stairs | 19.2 | 18.3 | 17.1 | **16.0** |
| table_soccer | 25.9 | 28.1 | 21.8 | **17.1** |
| transient | 21.5 | 19.4 | 18.3 | **16.8** |
| walking | 21.4 | 17.8 | 18.6 | **11.6** |
| working | 19.4 | 17.7 | **17.0** | 18.5 |
| wesad_amusement | 6.9 | 5.5 | 6.8 | **3.1** |
| wesad_baseline | 8.6 | 6.4 | 5.6 | **3.6** |
| wesad_meditation | 5.6 | 4.3 | 4.0 | **2.7** |
| wesad_stress | 8.4 | 10.2 | **10.4** | 11.2 |

![Lever 5b, WESAD val: real vs generated ECG](figures/l5b_overlay_wesad_val.png)
![Lever 5b, DaLiA val: real vs generated ECG](figures/l5b_overlay_dalia_val.png)

**Reading:**
- **Best model so far at every length:** 16 s 9.13 → 8.50, 8 s 15.32 → 14.07, 4 s 22.14 → 21.23. At 16 s **all four people now beat the PPG** (closest: wesad_S10, 3.75 vs 3.90). At 8 s one person, dalia_S12, beats the PPG for the first time (18.85 vs 19.11). At 8 s the generated ECG wins or ties 5 of 13 activities (cycling, driving tie, sitting, working, stress).
- **But the shape of the training curve changed the story from lever 5.** The best epoch is 15, *before* the learning rate started shrinking (epoch 17). During epochs 17–32 val HR MAE did not improve; it settled at about 23.2–23.4, while `cyc` kept falling. So "the gain comes while the learning rate shrinks" (lever 5) does not hold up, and training past about 15 epochs does not help.
- **Part of the gain is likely selection, not a better model.** val HR MAE jumps 1–3 bpm between neighbouring epochs. `best.pt` is the lowest of 32 noisy values, checked on the same 4 val people the results are reported on; the lowest of 32 tends to be luckier than the lowest of 16. The per-person improvements are small but all in the same direction, so the model is probably slightly better, but by less than the table suggests.
- **Overlays:** unchanged in kind: one spike per real beat at the right rate, constant shift and offset (not affecting HR). DaLiA "worst" (dalia_S12) is again a window where the generated ECG is noise with no clear beats.

**Decision:**
- **Lever 5b is kept: it is the new best model** (`ckpt/l5b_long32/best.pt`, 16 s 8.50 vs PPG 11.29).
- **Stop lengthening training**: epochs 17–32 brought nothing. Further gains have to come from a different change.
- Remaining planned options: lever 4 (accelerometer gating, no GPU, secondary result only) and lever 3 (motion augmentation, about 8–10 h GPU, targets the remaining arm-movement gap: table soccer 21.8 vs 17.1, walking 18.6 vs 11.6). Or stop the levers here and run the one-time test (C8) with lever 5b.

### Selection check · Lever 5b's last epoch instead of its best (2026-12-11)

**Why:** `best.pt` (epoch 15) is the lowest of 32 noisy val scores, chosen on the same 4 val people that the results are reported on, so its val numbers are flattered by the choice. `last.pt` (epoch 32) was never chosen for its score, so it shows what the same training gives without that luck. Same evaluation (`scripts/evaluate.py`, wrist val). Results in `MyDrive/ppg2ecg/results/l5b_last/`.

**Table 21 · Wrist val, HR MAE (bpm)**

| HR stretch | L5b best.pt (epoch 15, chosen) | L5b last.pt (epoch 32, not chosen) | Difference | PPG |
|---:|---:|---:|---:|---:|
| 4 s | 21.23 | 23.36 | 2.13 | **16.74** |
| 8 s | 14.07 | 15.69 | 1.62 | **12.79** |
| 16 s | **8.50** | **9.44** | 0.94 | 11.29 |

Verdict for `last.pt`: `{'4': False, '8': False, '16': True}`.

**Reading:**
- **The 16 s pass does not depend on a lucky epoch.** The unchosen epoch 32 still beats the PPG at 16 s by 1.86 bpm.
- **Choosing the best epoch is worth roughly 1 bpm at 16 s and 2 bpm at 4 s** on these 4 people. That is about how much the chosen model's val numbers are flattered, and about what to expect the test numbers to come out worse than val (on top of any differences between the val and test people).
- Lever 5b's `last.pt` (9.44) is about the same as lever 5's `best.pt` (9.13), which fits the earlier reading: training past about 15 epochs adds little.
- **For the final test:** with `best.pt` at 8.50 and a selection effect of about 1 bpm, a 16 s test result around 9.5 vs the PPG's would still pass if the test people behave like the val people. With only 6 test people that is far from certain; the margin per person at 16 s was small for the WESAD val people (0.15 and 0.49 bpm).

### Lever 3, stage A · E1 with motion augmentation (notebook 11)

**Source:** `notebooks/11_l3_motion.ipynb`, Steps A1–A4, config `configs/l3_pretrain.yaml` (= `e1_run2b.yaml` with `augment_p: 0.5`). Hospital training sets; model selection on hospital val. Stopped early after epoch 18 (10 epochs without improvement); `ckpt/l3_pretrain/best.pt` = **epoch 8** (hospital val 22.02). Wall time 0.59 h. Results in `MyDrive/ppg2ecg/results/l3_pretrain/`.

**Training log, val HR MAE (hospital, 4 s) by epoch:** 66.06, 30.47, 30.35, 24.73, 24.73, 25.47, 24.20, **22.02**, 24.60, 24.18, 28.13, 27.66, 24.24, 28.30, 28.98, 31.11, 24.38, 26.00. `cyc` 0.384 → 0.084; `d_f` mostly ≈ 0.001 with brief jumps (0.065 at epoch 7, 0.046 at epoch 18); failure rate ≈ 0.

**Table 22 · Stage A vs E1 run 2b (no wrist data in either), HR MAE (bpm)**

| HR stretch | Hospital: E1 run 2b | Hospital: **L3 pretrain** | Hospital: PPG | Wrist: E1 run 2b | Wrist: **L3 pretrain** | Wrist: PPG |
|---:|---:|---:|---:|---:|---:|---:|
| 4 s | 22.26 | **21.96** | 12.00 | 30.61 | **25.84** | 16.74 |
| 8 s | 14.05 | **13.78** | 7.79 | 21.36 | **17.45** | 12.79 |
| 16 s | 4.43 | **4.30** | 3.03 | 12.67 | **10.65** | 11.29 |

Wrist verdict: `{'4': False, '8': False, '16': True}`; hospital: False everywhere.

**Reading:**
- **Motion augmentation alone closes much of the wrist gap.** Without seeing a single wrist window, the wrist error drops by 4.8 / 3.9 / 2.0 bpm (4 / 8 / 16 s), far more than run-to-run noise (about 1 bpm). It already beats the PPG at 16 s on the wrist, and it is about as good as **E2** (24.61 / 16.97 / 10.88), which needed wrist fine-tuning to get there.
- **The clean hospital skill did not suffer:** hospital val is slightly better at every length (within noise). So the fake motion did not cost anything on clean data.
- So a large part of the "domain gap" between hospital and wrist PPG is motion, and the fake motion in `augment.py` imitates enough of it to help.
- As for E1 run 2b, the val score jumps a lot between epochs (22–31 after epoch 8), and `best.pt` is the lowest of 18. Its wrist numbers were not used to choose it (selection is on hospital val only), so the wrist gain is not flattered by that choice.

**Decision:** stage A passes the check in Step B1 (run l3_pretrain, augment_p 0.5, hospital val 22.02 < 26). Go on to stage B: fine-tune from `ckpt/l3_pretrain/best.pt` with lever 5b's setup and compare with lever 5b (16 s: 8.50).

### Lever 3, stage B · Fine-tune the motion-augmented E1 (notebook 11): rejected

**Source:** `notebooks/11_l3_motion.ipynb`, Steps B1–B6, config `configs/l3_finetune.yaml` (= `l5b_long32.yaml`, started from `ckpt/l3_pretrain/best.pt`). 32 epochs, one training (the Step B2 output also shows a `--resume` started after epoch 32; it did nothing). `ckpt/l3_finetune/best.pt` = **epoch 28** (val 21.40). Wall time 1.20 h. Results in `MyDrive/ppg2ecg/results/l3_finetune/`.

**Note on lever 5b's files:** in this session `results/l5b_long32/wrist_val/summary.json` was not found, although the folder exists and the 2026-12-11 evaluation reported writing it. Step B5 re-evaluated `ckpt/l5b_long32/best.pt` and got the same numbers to the second decimal (21.23 / 14.07 / 8.50), so the evaluation is reproducible and Table 18 stands.

**Training log, val HR MAE (wrist, 4 s) by epoch:** 27.78, 24.94, 26.52, 23.83, 27.73, 24.81, 24.57, 24.54, 24.24, 24.86, 23.50, 25.23, 24.26, 24.78, 23.39, 23.23, 25.07, 23.36, 25.21, 23.99, 24.57, 25.21, 21.68, 22.45, 23.04, 21.95, 21.78, **21.40**, 21.63, 21.78, 21.78, 21.91. `paired_l1` flat at about 0.264; `cyc` 0.121 → 0.050; `d_f` → 0.0000; failure rate ≤ 0.06 %.

**Table 23 · Wrist val, HR MAE (bpm)**

| HR stretch | L3 pretrain only (no wrist data) | **L3 fine-tuned** | L5b (best so far) | PPG |
|---:|---:|---:|---:|---:|
| 4 s | 25.84 | 21.45 | **21.23** | 16.74 |
| 8 s | 17.45 | 15.83 | **14.07** | 12.79 |
| 16 s | 10.65 | 11.45 | **8.50** | 11.29 |

L3 fine-tuned verdict: `{'4': False, '8': False, '16': False}` (16 s: 11.45 vs 11.29).

**Table 24 · Per person, 16 s (bpm)**

| Person | L5b | L3 fine-tuned | PPG |
|---|---:|---:|---:|
| dalia_S1 | **11.21** | 14.45 | 13.66 |
| dalia_S12 | **12.03** | 17.15 | 18.69 |
| wesad_S10 | **3.75** | 4.69 | 3.90 |
| wesad_S14 | **3.63** | 5.04 | 4.12 |

At 4 s the two are close for each person (L3 slightly better for the DaLiA people, worse for the WESAD people); at 8 and 16 s L3 is worse for every person.

**Table 25 · By activity, 8 s (bpm)**

| Activity | L5b | L3 fine-tuned | PPG |
|---|---:|---:|---:|
| cycling | **5.2** | 6.1 | 6.4 |
| driving | 16.6 | 22.0 | 16.6 |
| lunch | 19.6 | 21.7 | **18.0** |
| sitting | **31.5** | 35.9 | 33.5 |
| stairs | 17.1 | 17.9 | **16.0** |
| table_soccer | 21.8 | 23.6 | **17.1** |
| transient | 18.3 | 19.8 | **16.8** |
| walking | 18.6 | 15.6 | **11.6** |
| working | **17.0** | 19.4 | 18.5 |
| wesad_amusement | 6.8 | 9.6 | **3.1** |
| wesad_baseline | 5.6 | 6.5 | **3.6** |
| wesad_meditation | 4.0 | 6.0 | **2.7** |
| wesad_stress | **10.4** | 10.8 | 11.2 |

![Lever 3 fine-tuned, WESAD val](figures/l3ft_overlay_wesad_val.png)
![Lever 3 fine-tuned, DaLiA val](figures/l3ft_overlay_dalia_val.png)

**Reading:**
- **The head start from motion pretraining did not survive fine-tuning.** At 4 s the fine-tuned model ends up where lever 5b is (21.45 vs 21.23, a tie), and at 8 and 16 s it is clearly worse (by 1.8 and 3.0 bpm, for every person). It even fails the 16 s bar, and at 16 s it is worse than its own starting point before fine-tuning (10.65).
- **Likely reading:** fine-tuning on real wrist data teaches the model about real wrist motion anyway, so the fake-motion pretraining adds little by the end. The one activity it was aimed at, walking, did improve (18.6 → 15.6), but most others got worse.
- **4 s and 16 s disagree.** The training script picks `best.pt` by the 4 s val score, while the project's chosen length is 16 s. Here the 4 s score says "tie" and the 16 s score says "clearly worse". A 16 s error does not average out a model's random beat mistakes the way it averages out real noise: if a model regularly adds or drops beats over long stretches (the WESAD "worst" overlay shows a stretch with extra generated beats, i.e. too high a rate), that bias stays in the 16 s number. So a model can tie at 4 s and still lose at 16 s. This also means `best.pt` is chosen on a different length than the one we report: worth stating in the report as a limitation.
- One run each, so part of the gap may be run-to-run noise, but a 3 bpm gap at 16 s with every person worse is more than the noise seen so far (about 1 bpm).

**Decision:**
- **Lever 3 is rejected.** Lever 5b (`ckpt/l5b_long32/best.pt`) stays the final model: wrist val 16 s 8.50 vs PPG 11.29.
- Stage A's result (motion augmentation helps a lot *without* wrist data) is still worth reporting: it shows how much of the hospital-to-wrist gap is motion, and would matter where no wrist training data exists.
- All planned levers are now done (1, 2, 2b, 3, 5, 5b; 4 is a no-GPU secondary analysis). **Next: the one-time final test (C8) with lever 5b at 16 s.**

### Ensemble · Median HR of lever 5b + lever 5 + lever 2 (notebook 12, Part 1)

**Source:** `notebooks/12_ensemble_e5.ipynb`, Steps E1–E2. `scripts/evaluate.py` with three checkpoints: `ckpt/l5b_long32/best.pt` (epoch 15), `ckpt/l5_long/best.pt` (epoch 16), `ckpt/l2_paired/best.pt` (epoch 8), all checked in Step E1. Each generator makes its own ECG from the same PPG; the generated-ECG HR of each stretch is the **median of the three HRs** (a member that fails on a stretch is skipped; the stretch fails only if all three fail). Waveform metrics and overlay pictures are lever 5b's. No training. Results in `MyDrive/ppg2ecg/results/ens_l5b_l5_l2/`. The members and the "clear win" rule (lower at 16 s and 8 s, and at 16 s for at least 3 of 4 people) were fixed before this result.

**Table 26 · Wrist val, HR MAE (bpm)**

| HR stretch | Lever 5b | **Ensemble** | PPG |
|---:|---:|---:|---:|
| 4 s | 21.23 | **20.51** | 16.74 |
| 8 s | 14.07 | **13.78** | 12.79 |
| 16 s | 8.50 | **8.41** | 11.29 |

Verdict `{'4': False, '8': False, '16': True}`. Clear-win check: **passed** (16 s and 8 s lower; 16 s lower for 3 of 4 people).

**Table 27 · Per person (bpm)**

| Person | 4 s L5b | 4 s Ens. | 8 s L5b | 8 s Ens. | 16 s L5b | 16 s Ens. | 16 s PPG |
|---|---:|---:|---:|---:|---:|---:|---:|
| dalia_S1 | 26.35 | **25.66** | 18.49 | **18.27** | 11.21 | **11.04** | 13.66 |
| dalia_S12 | **27.69** | 27.94 | **18.85** | 19.43 | **12.03** | 12.15 | 18.69 |
| wesad_S10 | 11.69 | **10.44** | 6.87 | **5.76** | 3.75 | **3.59** | 3.90 |
| wesad_S14 | 12.96 | **11.30** | 7.02 | **6.22** | 3.63 | **3.47** | 4.12 |

**Table 28 · By activity, 8 s (bpm)**

| Activity | Lever 5b | Ensemble | PPG |
|---|---:|---:|---:|
| cycling | 5.2 | **4.9** | 6.4 |
| driving | **16.6** | 19.2 | **16.6** |
| lunch | 19.6 | 20.2 | **18.0** |
| sitting | **31.5** | 32.3 | 33.5 |
| stairs | 17.1 | 17.8 | **16.0** |
| table_soccer | 21.8 | 23.9 | **17.1** |
| transient | 18.3 | 17.8 | **16.8** |
| walking | 18.6 | 17.7 | **11.6** |
| working | 17.0 | **15.4** | 18.5 |
| wesad_amusement | 6.8 | 3.8 | **3.1** |
| wesad_baseline | 5.6 | 5.3 | **3.6** |
| wesad_meditation | 4.0 | 3.0 | **2.7** |
| wesad_stress | 10.4 | **8.9** | 11.2 |

**Reading:**
- **Better at every length, by different amounts:** 4 s −0.72, 8 s −0.29, 16 s −0.09 bpm. The 16 s gain is tiny, well within run-to-run noise; the rule calls it a "clear win" only because it set no minimum margin, which in hindsight it should have.
- **Where it helps:** mostly the calm WESAD people (8 s: S10 6.87 → 5.76, S14 7.02 → 6.22; amusement 6.8 → 3.8, meditation 4.0 → 3.0, now close to the PPG's 3.1 and 2.7). There the three models' beats are mostly right, and the median removes the occasional extra or missed beat of one model. DaLiA with heavy arm movement (driving, table soccer) is slightly worse: when all three models struggle, they don't fail in different enough ways for the median to fix it.
- **No added picking luck from the ensemble itself:** the members and the rule were fixed beforehand and it was run once. (Lever 5b's own picking luck, about 1 bpm at 16 s, is still inside it.)
- **Cost:** three generators instead of one at prediction time; negligible here.

**Decision:** by the rule set in advance, **the ensemble replaces lever 5b as the candidate final model**, with the caveat that its gain at 16 s (the reported length) is small; the clearer gains are at 4 and 8 s. Still to compare: E5 (notebook 12, Part 2). For future comparisons, a clear win should also need a minimum margin (for example 0.5 bpm at 16 s).

### E5 · Lever 5b without the frequency discriminator (notebook 12, Part 2)

**Source:** `notebooks/12_ensemble_e5.ipynb`, Steps F1–F6, config `configs/e5_nofreq.yaml` (= `l5b_long32.yaml` with `use_freq_disc: false`), started from `ckpt/e1_run2b/best.pt`. 32 epochs; `ckpt/e5_nofreq/best.pt` = **epoch 12** (val 21.80). **Wall time 0.54 h** (lever 5b: 1.20 h). Results in `MyDrive/ppg2ecg/results/e5_nofreq/`.

**Rule for E5, set after the ensemble result but before E5's:** E5 becomes the final model only if it beats the **ensemble** by at least **0.5 bpm at 16 s**, and is also lower at 8 s and at 16 s for at least 3 of 4 people.

**Training log, val HR MAE (wrist, 4 s) by epoch:** 27.72, 24.84, 24.89, 25.63, 27.75, 23.92, 24.58, 22.85, 22.86, 22.79, 22.11, **21.80**, 25.27, 23.45, 22.75, 22.47, 23.65, 24.14, 22.75, 22.67, 22.99, 22.49, 22.55, 22.20, 22.30, 22.91, 22.35, 22.83, 22.85, 22.94, 23.06, 23.08. `paired_l1` ≈ 0.26 throughout; `cyc` 0.115 → 0.054; `d_f` = 0 (no frequency detectives).

**Table 29 · Wrist val, HR MAE (bpm)**

| HR stretch | Lever 5b | **E5** | Ensemble | PPG |
|---:|---:|---:|---:|---:|
| 4 s | 21.23 | 21.89 | **20.51** | 16.74 |
| 8 s | 14.07 | 14.27 | **13.78** | 12.79 |
| 16 s | 8.50 | **8.28** | 8.41 | 11.29 |

E5 verdict `{'4': False, '8': False, '16': True}`. Per person at 16 s E5 is slightly lower than lever 5b for all four (S1 11.12, S12 11.53, S10 3.62, S14 3.58) and the closest of the three to the ensemble; at 4 and 8 s it is mixed. 8 s by activity: lower than lever 5b on walking (17.2) and stress (8.5), higher on driving (19.3), table soccer (24.2) and amusement (8.3).

![E5, WESAD val](figures/e5_overlay_wesad_val.png)
![E5, DaLiA val](figures/e5_overlay_dalia_val.png)

**Reading:**
- **The frequency discriminator does not matter for HR accuracy here.** Without it the model is within noise of lever 5b at every length (16 s −0.22, 8 s +0.20, 4 s +0.66 bpm). Its feedback was saturated in every run (`d_f` ≈ 0.0001), and removing it changed nothing measurable. Overlays look the same as lever 5b's.
- **But it costs half the training time:** 0.54 h vs 1.20 h for the same 32 epochs. For the report (design doc E5): the frequency discriminator can be dropped with no loss in HR accuracy and a 2× speed-up.
- **E5 vs the ensemble (the rule above):** 16 s 8.28 vs 8.41, a gap of 0.13 bpm, below the 0.5 bpm margin; and worse at 8 s (14.27 vs 13.78). **Not a win.**
- Not tried: an ensemble that includes E5. The ensemble's members were fixed in advance; adding members after seeing results would be picking on the same 4 people again.

**Decision:** **the ensemble (lever 5b + lever 5 + lever 2, median HR) is the final model.** On wrist validation: 16 s 8.41 vs PPG 11.29, all 4 people below the PPG at 16 s; still behind the PPG at 4 s (20.51 vs 16.74) and 8 s (13.78 vs 12.79). The window length was chosen by lever 1: **16 s**. Next: the one-time final test (C8) with this ensemble.

---

## FINAL TEST · Wrist test people, run once (2026-12-14)

**Source:** `notebooks/13_final_test.ipynb`, run **once**. Model: the ensemble of `ckpt/l5b_long32/best.pt` (epoch 15), `ckpt/l5_long/best.pt` (epoch 16) and `ckpt/l2_paired/best.pt` (epoch 8); generated-ECG HR per stretch = median of the three. All choices (model, members, window length 16 s) were made on validation before this run. Step 2's checks passed: expected checkpoints, no test set used by any member, no earlier test results. Test people: DaLiA S2, S4, S15 and WESAD S2, S4, S17 (10,925 windows of 4 s), never used for training or any choice. Low-motion threshold from `dalia_train` only. Results in `MyDrive/ppg2ecg/results/FINAL_wrist_test/` (with `RUN_ONCE.txt`).

### Table 30 · The hard bar: HR MAE (bpm), ALL test windows

| HR stretch | Generated ECG | Wrist PPG | Stretches | Verdict |
|---:|---:|---:|---:|---|
| 4 s | 24.36 | **19.49** | 10,925 | FAIL |
| 8 s | 15.23 | **13.83** | 5,460 | FAIL |
| **16 s (chosen)** | **8.41** | 11.48 | 2,728 | **PASS** |

**At the window length chosen in advance (16 s), heart rate from the generated ECG beats heart rate from the wrist PPG on unseen people: 8.41 vs 11.48 bpm (27 % lower).** Failure rates: generated ECG 0.08 % / 0 / 0, PPG 1.67 % / 0.02 % / 0 (4 / 8 / 16 s).

![Final test: HR error by window length](figures/final_test_hr_bars.png)

### Table 31 · Per person, HR MAE (bpm)

| Person | 4 s gen | 4 s PPG | 8 s gen | 8 s PPG | **16 s gen** | **16 s PPG** | 16 s: gen better by |
|---|---:|---:|---:|---:|---:|---:|---:|
| dalia_S15 | 23.85 | 19.85 | 14.79 | 13.51 | **7.68** | 10.94 | 3.26 |
| dalia_S2 | 20.86 | 15.09 | 12.79 | 9.44 | **6.68** | 6.83 | 0.15 |
| dalia_S4 | 21.91 | 17.82 | 13.79 | 11.01 | 8.67 | **8.16** | −0.51 |
| wesad_S17 | 27.35 | 21.88 | 18.68 | 17.17 | **11.26** | 14.73 | 3.47 |
| wesad_S2 | 26.49 | 19.27 | 16.29 | 12.31 | **8.63** | 9.04 | 0.41 |
| wesad_S4 | 28.15 | 25.01 | **16.78** | 22.22 | **8.35** | 22.11 | 13.76 |

### Table 32 · By activity, HR MAE (bpm)

| Activity | 8 s gen | 8 s PPG | 16 s gen | 16 s PPG |
|---|---:|---:|---:|---:|
| cycling | **13.6** | 13.9 | **10.0** | 10.7 |
| driving | 15.9 | **11.9** | 7.8 | **7.4** |
| lunch | 10.8 | **8.7** | **4.6** | 5.0 |
| sitting | **23.7** | 24.9 | **13.2** | 27.2 |
| stairs | **15.4** | 17.3 | **15.9** | 16.4 |
| table_soccer | 17.8 | **10.6** | 10.4 | **6.6** |
| transient | 13.9 | **10.4** | 7.7 | **7.3** |
| walking | 9.2 | **7.4** | **5.5** | 5.7 |
| working | 11.6 | **8.5** | **5.9** | 6.4 |
| wesad_amusement | 17.3 | **14.7** | **8.6** | 12.8 |
| wesad_baseline | **13.8** | 18.2 | **5.9** | 16.2 |
| wesad_meditation | **17.8** | 18.7 | **8.2** | 15.9 |
| wesad_stress | 15.8 | **12.4** | 10.7 | **10.5** |

Age group: all test people are 18–40 (16 s: 8.41 vs 11.48), so no age breakdown is possible.

**Low motion only (secondary, never replaces the verdict):** 4 s 20.96 vs 16.57, 8 s 11.62 vs 11.69, 16 s **5.65** vs 11.60, but it covers only 18.4 / 14.8 / **10.6 %** of stretches.

### Table 33 · Waveform scores (lever 5b's waveforms; lower is better)

| Group | RMSE | PRD (%) | Fréchet | Windows |
|---|---:|---:|---:|---:|
| **Test, all** | 0.374 | 108.2 | 0.715 | 10,925 |
| Test, DaLiA | 0.393 | 140.6 | 0.707 | 6,322 |
| Test, WESAD | 0.347 | 63.7 | 0.725 | 4,603 |
| *Validation, all* | *0.377* | *99.1* | *0.693* | *7,039* |

Per test person: RMSE 0.317–0.476, PRD 60–219 % (dalia_S15 highest: 0.476, 218.9 %), Fréchet 0.66–0.79.

![Final test, WESAD](figures/final_test_overlay_wesad.png)
![Final test, DaLiA](figures/final_test_overlay_dalia.png)
![Final test, spectrogram of the median window](figures/final_test_spectrogram.png)

### Reading

- **The hard bar is met on the test people at the chosen length.** 16 s: 8.41 vs 11.48 bpm. The test result equals the validation result (8.41), so the ~1 bpm "picking luck" seen on validation did not show up as a drop here; the margin over the PPG is even slightly larger (3.07 vs 2.88 bpm), because the PPG did worse on these people.
- **It is a pass for most people, not all, and one person weighs a lot.** At 16 s the generated ECG is better for 5 of 6 people, but for two of them only barely (dalia_S2 by 0.15, wesad_S2 by 0.41), and dalia_S4 is 0.51 worse. wesad_S4 contributes the biggest gap (8.35 vs 22.11): the PPG fails badly for this person and the generated ECG doesn't. Per-person gains: median 1.8 bpm. With 6 people, "5 of 6 better" is suggestive but not statistically conclusive (sign test p ≈ 0.11).
- **4 s and 8 s still fail**, as on validation: short stretches have too few beats for the median to outvote the generated ECG's occasional extra or missed beat.
- **Where it wins:** sitting (13.2 vs 27.2) and calm WESAD (baseline 5.9 vs 16.2, meditation 8.2 vs 15.9) at 16 s. On these test people the PPG struggles even at rest (unlike the calm validation people, where the PPG was excellent), and the generated ECG's beats stay steadier. **Where it loses:** table soccer (10.4 vs 6.6) and, by small margins, driving, transient and stress. Heavy arm movement remains the weak spot.
- **Waveform shape is the weak part.** RMSE is about 0.37 on a −1…1 scale and PRD is around 100 %: the point-by-point error is about as large as the real ECG itself. The main reasons are visible in the overlays: constant time shift, a level offset (dalia_S15's generated trace sits well below the real one, hence its 219 % PRD), and extra jagged detail. When the trace is good (WESAD "best"), the shape is close to the real ECG, QRS and T waves included. Test and validation waveform scores are about the same, so the shape quality generalises; it is just modest.
- **Spectrogram:** the real ECG has almost no power above ~45 Hz (the band filter from data preparation), while the generated ECG still has power at 45–64 Hz. This is the jagged high-frequency detail in the overlays. A low-pass filter on the output would likely remove it; that is **future work**: changing anything now would mean the test had been used to tune the model.
- **What the result supports:** a realistic ECG-style waveform from wrist PPG whose **16 s heart rate is more accurate than the PPG's own** on unseen people, mostly because it is more robust where the wrist PPG fails. **What it does not support:** beat-level (4–8 s) heart rate, waveform-detail use, or any diagnosis (out of scope; the data is mostly normal rhythm).

**This is the final result. The test is not to be run again.**
