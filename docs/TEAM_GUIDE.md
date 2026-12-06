# Team Guide: Wrist PPG → ECG with a GAN

**Who this is for:** the two of us. It assumes you know basic Python, but **nothing** about GANs, signal processing or this codebase.

**What it gives you:**
- **Part A** explains every idea from zero.
- **Part B** walks through our code file by file.
- **Part C** is the step-by-step plan from today to the final presentation.
- **Parts D–F** cover troubleshooting, a glossary, and practice questions for the defence.

Read Part A first, even if it feels slow. Everything else builds on it.

> **Where things stand today (25 Nov 2026):**
> - **Done:** all the code (data pipeline, model, training, evaluation). It has 185 automated tests, all passing.
> - **Not done yet:** it has **not** been run on real data. Everything from here on is downloading data, running the code on free cloud GPUs, reading the results, and presenting them.

---

## Table of contents

- **Part A — The ideas, from zero**
  - A1. What we are building, in one picture
  - A2. The two signals: ECG and PPG
  - A3. Why converting PPG to ECG is hard (our four "mismatches")
  - A4. Neural networks in five minutes
  - A5. What a GAN is
  - A6. What a CycleGAN is
  - A7. What CardioGAN adds (attention U-Net, two kinds of judge)
  - A8. Our project's plan: pretrain on hospital, adapt to wrist
  - A9. How we decide if it worked (the "hard bar")
- **Part B — The code, file by file**
  - B1. Repository map
  - B2. Stage 1: raw files → `Record` (loaders)
  - B3. Stage 2: `Record` → clean 4-second windows (preprocessing)
  - B4. Stage 3: splitting people into train / val / test
  - B5. Stage 4: feeding windows to PyTorch (datasets, augmentation)
  - B6. Stage 5: the networks
  - B7. Stage 6: one training step, line by line
  - B8. Stage 7: the training loop, checkpoints, logs
  - B9. Stage 8: evaluation and the verdict
  - B10. Every config field explained
  - B11. The safety guards (errors that are there on purpose)
- **Part C — The roadmap to the final product**
  - C0. Accounts and one-time setup
  - C1. Download the datasets
  - C2. Verify the two unverified file formats
  - C3. Prepare the windows
  - C4. Sanity checks before spending GPU hours
  - C5. Experiment E1: hospital only
  - C6. E2 (main result), E3 and E2-small
  - C7. Improvement levers until we beat the PPG
  - C8. The one-time final test
  - C9. Optional extras E4 and E5
  - C10. Report, slides and rehearsal
  - C11. Day-by-day calendar
- **Part D — Troubleshooting**
- **Part E — Glossary**
- **Part F — Questions the examiners may ask (with answers)**

---

# Part A — The ideas, from zero

## A1. What we are building, in one picture

```
 smartwatch (wrist)                              our model                       output
 green light sensor  ──►  PPG signal  ──►  [ Generator network G_E ]  ──►  an ECG-like signal
 (cheap, noisy)          (blood volume pulse)    (learned with a GAN)          (what a chest ECG
                                                                                would have shown)
```

- **Input:** a 4-second piece of wrist PPG.
- **Output:** a 4-second ECG waveform.
- **Learned from:** examples where both signals were recorded on the same person at the same time.

Hospital data is the big, clean reference. Wrist data is smaller and dirtier.

**How we prove it's useful:** a smartwatch can already estimate heart rate from PPG. We must show that heart rate measured from our **generated ECG** is *more accurate* than heart rate measured straight from the PPG. That's the "hard bar" (A9).

## A2. The two signals: ECG and PPG

**ECG (electrocardiogram)** measures the heart's **electrical** activity, using electrodes on the chest.
- Every heartbeat gives a recognisable shape, shown below.
- The **R-peak** is the tall spike. It's sharp and easy to find, so ECG is the gold standard for heart rate.
- Heart rate = 60 ÷ (seconds between R-peaks). R-peaks 0.8 s apart → 75 beats per minute (bpm).

```
        R
        |
   P    |     T
  _/\__/ \  _/ \___
        Q S
```

**PPG (photoplethysmogram)** measures **blood volume** with light.
- An LED shines into the skin and a sensor measures how much light comes back.
- Each heartbeat pushes a wave of blood through the vessels, which changes how much light is absorbed. So PPG shows a smooth bump per heartbeat.
- The bump arrives about **0.2–0.3 s after** the R-peak, because the pressure wave takes time to travel from heart to wrist. This is the **pulse arrival time**, and our code corrects for it (B3).

**Two kinds of PPG matter in our project:**

| | Hospital (fingertip) | Smartwatch (wrist) |
|---|---|---|
| Light | Red / infrared | Green |
| Geometry | **Transmitted**: light goes *through* the finger | **Reflected**: light bounces back from the skin |
| Person | Lying still in a hospital bed | Walking, cycling, typing |
| Quality | Clean | Noisy, especially with **motion artefacts** |

## A3. Why converting PPG to ECG is hard (our four "mismatches")

Our model learns mostly from hospital data, but must work on wrist data. The two differ in four ways, and these are the heart of our project's story:

1. **Light and measurement:** transmitted red/IR at the finger vs reflected green at the wrist. The waveform shape differs.
2. **Population:** ICU patients vs healthy volunteers. Sick hearts and medications change the signals.
3. **Age:** hospital data spans children (CapnoBase) to the elderly (BIDMC, VitalDB). The wrist datasets are only young adults (about 21–55). Arteries stiffen with age, which changes the PPG shape.
4. **Motion:** hospital patients lie still, while wrist subjects move. Movement makes the PPG jump around, and that's the main reason watch heart rate is wrong.

When a model trained in one setting is used in another, it usually gets worse. This is called **domain shift**. Experiment E1 measures how big that drop is.

## A4. Neural networks in five minutes

A **neural network** is a big function with millions of adjustable numbers called **weights**. It takes an input (512 PPG numbers) and produces an output (512 ECG numbers).

**Training** means adjusting the weights so the outputs get better:
1. **Forward pass:** feed in a batch of examples and get outputs.
2. **Loss:** compute one number that says how bad the outputs are. Lower is better.
3. **Backward pass (backpropagation):** calculus works out, for every weight, which direction would lower the loss.
4. **Optimizer step:** nudge every weight a tiny bit in that direction. We use the optimizer **Adam**.
   - The size of the nudge is the **learning rate (lr)**. Ours is 0.0001.

Repeat thousands of times.

**Words you'll see constantly:**
- **Batch:** a group of examples processed together. Ours has 128 windows.
- **Step:** one forward + backward + update on one batch.
- **Epoch:** one full pass over all training examples. E1 has about 270 steps per epoch.
- **GPU:** a graphics card. It does the maths about 50× faster than a CPU, which is why we train on Kaggle or Colab.
- **Overfitting:** memorising the training examples instead of learning the general pattern. We detect it with a **validation set**, which is data the model never trains on but which we check after every epoch.
- **Convolution (conv):** the basic building block for signals. A small filter, e.g. 16 samples long, slides along the signal looking for a pattern (an edge, a peak, a bump). The network learns which patterns to look for.

## A5. What a GAN is

**GAN = Generative Adversarial Network.** It has two networks that compete:

- The **Generator (G)** is the forger. It takes PPG and tries to produce a convincing ECG.
- The **Discriminator (D)** is the detective. It looks at an ECG and says "real" or "fake".

Training alternates:
1. **Train D:** show it real ECGs (label "real") and G's fakes (label "fake"). D gets better at spotting fakes.
2. **Train G:** G is rewarded when D is fooled into saying "real". G gets better at forging.

Over time both improve, and G's output becomes realistic: sharp R-peaks, correct P and T waves.

**Why not just a normal network?** A plain network trained with "match the ECG point by point" tends to produce **blurry, averaged** waveforms. When it's unsure where a peak goes, the safest answer is a smeared bump. The discriminator punishes blur, because real ECGs are never blurry. That's the main argument for a GAN, and why experiment E5 tests the discriminator's value.

**Our flavour, LSGAN (least-squares GAN):**
- D outputs a score: 1 means "real", 0 means "fake".
- The loss is the squared distance from the target.
- It's more stable than the original GAN formula. This is a documented deviation from the CardioGAN paper, which used the log loss.

## A6. What a CycleGAN is

A CycleGAN uses **two generators and a round trip**:
- **G_E:** PPG → ECG (this is the one we actually want)
- **G_P:** ECG → PPG

**Cycle consistency:** if you turn a PPG into an ECG and back again, you should get your original PPG.

```
real PPG ──G_E──► fake ECG ──G_P──► reconstructed PPG      should ≈ real PPG
real ECG ──G_P──► fake PPG ──G_E──► reconstructed ECG      should ≈ real ECG
```

This forces G_E to keep the *information* in the input, i.e. the timing of each heartbeat. It can't produce a pretty ECG that has nothing to do with the input, because G_P couldn't recover the PPG from it.

**Why CycleGAN?** It can learn **without matched pairs**: you only need a pile of PPGs and a separate pile of ECGs. CardioGAN chose this, and it's what we chose (approach B). We *do* have pairs, so we use them for evaluation, and optionally as an extra loss (lever 2, C7).

## A7. What CardioGAN adds

CardioGAN is the published paper we follow: Sarkar & Etemad, AAAI 2021. On top of a plain CycleGAN it adds two things.

**1. The generator is an *attention U-Net*.**
- **U-Net:** an encoder squeezes the 512-sample signal down in 6 steps (512 → 256 → … → 8), learning more abstract features at each step. A decoder expands it back up to 512.
- **Skip connections:** at each level, the decoder also receives the encoder's features from the same level. These carry fine timing detail that would be lost in the squeeze. For us, that detail is *exactly when* each beat happens.
- **Attention gate:** before a skip connection is used, a small learned "gate" multiplies it by a 0-to-1 mask, so the network can emphasise useful parts (the beats) and suppress noise.

**2. Two kinds of discriminator per signal.**
- **Time discriminator:** looks at the raw waveform (512 samples).
- **Frequency discriminator:** looks at the **spectrogram**, a picture of which frequencies are present at each moment (computed with the STFT, the short-time Fourier transform). Our spectrogram is 128 frequencies × 128 time steps.
- **Why both:** a fake can look fine in time but have the wrong rhythm or harmonics. The frequency judge catches that.

That's 4 discriminators in total: time and frequency, for ECG and for PPG.

**The generator's total loss** (what G tries to minimise):

```
g_total = α·adv_t + β·adv_f + λ·cyc + paired·paired_l1
          3         1         30       0 (or 10 with lever 2)
```

- **`adv_t`:** how much the *time* judges caught G's fakes.
- **`adv_f`:** the same for the *frequency* judges.
- **`cyc`:** the round-trip error. λ = 30 makes it by far the biggest term, which keeps outputs faithful to the input.
- **`paired_l1`:** the direct "match the real ECG" error. It's only used when we turn on paired training.

## A8. Our project's plan: pretrain on hospital, adapt to wrist

| Experiment | What it trains on | The question it answers |
|---|---|---|
| **E1** | Hospital only | How badly does a hospital-trained model do on the wrist? (the size of the domain shift) |
| **E2** | Start from E1, then **fine-tune** on wrist training subjects | Does "hospital knowledge + a bit of wrist data" work? **Main result** |
| **E2-small** | Like E2, but only 5 wrist subjects | How little wrist data is enough? |
| **E3** | Hospital + wrist mixed from the start | Is fine-tuning better than mixing? |
| **E2+ (levers)** | E2 plus improvements | What gets us over the hard bar? |
| E4 (optional) | Wrist only | What does hospital data actually add? |
| E5 (optional) | Final model without the frequency judge | Does the frequency judge matter? |

**Fine-tuning** = start from already-trained weights (E1's), then keep training on new data (wrist), usually for fewer epochs.

## A9. How we decide if it worked (the "hard bar")

**The test.** On **6 wrist subjects the model never saw** (3 DaLiA + 3 WESAD):
- Measure heart rate (HR) from our **generated ECG**.
- Measure HR **directly from the wrist PPG** (what a watch does today).
- Compare both to the true HR from the **real chest ECG**.
- **PASS** if the generated-ECG error is lower than the PPG error.

**The error measure** is **MAE (mean absolute error)** in bpm. For example, if the true HR is 70 and we say 74, the error is 4. MAE averages that over all windows.

**Fairness rules** (examiners will check these, so they're built into the code):
- **Same windows:** both methods are scored on exactly the same time segments and segment length (4, 8 or 16 s).
- **Proper detectors:** each signal gets a good, standard peak detector. We don't make the PPG baseline look bad on purpose.
- **Failures count:** sometimes a detector finds no beats. Then that window's HR is "imputed by carry-forward" (we reuse the previous valid HR for that person, as a watch would). This rule is the same for both methods, and the failure rate is reported.
- **All windows are the headline:** the main number uses **all** test windows. We also show "low-motion only" numbers, but always with the % of time they cover, and never as the headline.
- **No peeking:** the test subjects are touched **once**, at the very end (C8). Every choice before that uses the **validation** subjects.

**Other numbers we report** (to describe waveform quality, not the verdict):
- **RMSE:** average point-by-point difference between generated and real ECG. Lower is better.
- **PRD:** the same idea as a percentage of the real signal's size.
- **Fréchet distance:** how far apart two curves are if you walk along both at once. It captures shape.

---

# Part B — The code, file by file

## B1. Repository map

```
ppg2ecg/
├── configs/e1.yaml              ← experiment settings (one YAML file per experiment)
├── docs/
│   ├── ppg-to-ecg-design.md     ← the design we agreed on (the "spec")
│   ├── superpowers/plans/...md  ← the build plan (Tasks 1–17)
│   └── TEAM_GUIDE.md            ← this file
├── scripts/                     ← the 3 commands you will run
│   ├── prepare_data.py          ← raw datasets → window files
│   ├── train.py                 ← train one experiment
│   └── evaluate.py              ← score a trained model → tables, verdict, plots
├── src/ppg2ecg/                 ← the library the scripts use
│   ├── config.py                ← constants + ExperimentConfig (reads the YAML)
│   ├── records.py               ← Record: one recording in a standard format
│   ├── loaders/                 ← one file per dataset; each returns a list of Records
│   ├── signals.py               ← resampling, filters, normalisation, cutting windows
│   ├── align.py                 ← fixes the PPG-arrives-late delay
│   ├── peaks.py                 ← finds heartbeats; computes HR
│   ├── quality.py               ← rejects bad windows
│   ├── windows.py               ← the whole preprocessing pipeline → WindowSet
│   ├── splits.py                ← assigns people to train/val/test
│   ├── augment.py               ← fake motion noise (lever 3)
│   ├── data.py                  ← PyTorch datasets (how batches are formed)
│   ├── models/generator.py      ← attention U-Net (G_E and G_P)
│   ├── models/discriminators.py ← time + frequency judges, spectrogram
│   ├── losses.py                ← the loss formulas and weights
│   ├── trainer.py               ← training step, training loop, checkpoints
│   ├── metrics.py               ← RMSE, PRD, Fréchet, HR error with carry-forward
│   ├── evaluate.py              ← all result tables + the verdict
│   └── plots.py                 ← figures for the report
├── tests/                       ← 185 automated tests (run: python -m pytest -q)
└── pyproject.toml               ← dependency list
```

**The whole pipeline in one line:**

```
raw files ─loaders─► Records ─windows.py─► {dataset}_{split}.npz ─train.py─► best.pt ─evaluate.py─► tables + verdict
```

## B2. Stage 1: raw files → `Record` (`loaders/`, `records.py`)

Every dataset comes in a different file format. Each loader reads one format and outputs the **same** structure, a `Record` (`records.py`):

| Field | Meaning |
|---|---|
| `subject_id` | Person ID with a dataset prefix, e.g. `dalia_S1`, `bidmc_01`. The prefix stops two datasets' "S1" being merged. |
| `dataset` | `dalia`, `wesad`, `bidmc`, `capno` or `pulsedb` |
| `domain` | `wrist` or `hospital` |
| `ppg`, `fs_ppg` | The PPG samples and their sampling rate (samples per second) |
| `ecg`, `fs_ecg` | The ECG samples and their rate |
| `age` | Years. NaN ("not a number") if unknown |
| `acc`, `fs_acc` | Wrist accelerometer (3 axes), wrist data only. Used to measure motion |
| `activity`, `fs_activity` | Activity label over time, e.g. "sitting" or "walking" (DaLiA); condition labels for WESAD |

**The five loaders:**

| Loader | Dataset | Files it expects | Rates |
|---|---|---|---|
| `dalia.py` | PPG-DaLiA (wrist) | `S1/S1.pkl` … `S15/S15.pkl` | PPG 64 Hz, ECG 700 Hz, ACC 32 Hz, activity 4 Hz |
| `wesad.py` | WESAD (wrist) | `S2/S2.pkl` … `S17/S17.pkl` (no S1, S12) + `S2_readme.txt` for age | Same as DaLiA; labels 700 Hz |
| `bidmc.py` | BIDMC (hospital) | `bidmc01.hea/.dat` … `bidmc53` (+ `bidmc01_Fix.txt` for age) | 125 Hz |
| `capnobase.py` | CapnoBase (hospital) | `*_8min.mat` (42 files) | 300 Hz |
| `pulsedb.py` | PulseDB (hospital, large) | `*.mat` "Subset" files | 125 Hz, 10-s segments |

> ⚠ **PulseDB's internal field names are a guess.** They are marked `# VERIFY` at the top of `pulsedb.py`, and Step C2 checks them.

## B3. Stage 2: `Record` → clean 4-second windows (`windows.py`)

`build_windows(records, overlap)` does this for every recording, in this order:

1. **Resample to 128 Hz** (`signals.resample`). All signals end up at the same rate. 128 Hz is plenty, since the useful content of ECG is below 45 Hz.
2. **Cut both to the same length.** PPG and ECG may end at slightly different times.
3. **Fill gaps temporarily.** Missing values (NaN) are bridged by straight lines *only so the filters don't break*. We remember where the gaps were, in a "mask".
4. **Band-pass filter** (`signals.bandpass_ecg` and `signals.bandpass_ppg`). A band-pass filter keeps only frequencies in a range and removes the rest.
   - **ECG, 3–45 Hz:** removes slow baseline drift (breathing, electrode movement) and 50/60 Hz mains hum.
   - **PPG, 1–8 Hz:** keeps the pulse (about 1–3 Hz) and its shape, and removes drift and fast noise.
5. **Align** (`align.py`). Estimate the pulse arrival delay:
   - For each R-peak, find the next PPG peak within 0.05–0.6 s, and take the **median** delay.
   - Then shift the PPG earlier by that amount, so each PPG bump lines up with its R-peak.
   - If there are fewer than 5 beats, it uses the default of 0.25 s.
   - It also works if the ECG lead is upside down; we had a bug there and fixed it.
6. **Z-score per person.** Subtract the person's mean and divide by their standard deviation. This puts everyone on the same scale, whatever their sensor gain.
7. **Cut into windows** of 512 samples (4 s).
   - **Train** subjects: 10% overlap between windows (more examples).
   - **Val/test** subjects: 0% overlap, so windows can be glued end to end into 8 s and 16 s segments later.
8. **Quality check** (`quality.window_ok`). A window is dropped with a reason:
   - `"nan"`: it touches a gap;
   - `"flat"`: the signal didn't change (sensor off);
   - `"clipped"`: more than 5% of the raw PPG is stuck at its maximum or minimum (sensor saturated);
   - `"no_rpeaks"`: the ECG has fewer than 2 beats (electrode problem).

   Whole recordings can be dropped as `"too_short"` or `"all_nan"`. Every drop is counted in `quality_log.csv`, which makes a good slide about how dirty wrist data is.
9. **Min-max scale** each window to the range −1…+1. The generator's last layer (tanh) outputs exactly this range.
10. **Attach metadata to each window:** subject, dataset, start time `start_s`, `record_idx` (which recording), `age`, `motion` (how much the wrist accelerometer moved: the standard deviation of its magnitude), and `activity` (the most common label in the window).

The result is a **`WindowSet`**: arrays `ppg[N,512]` and `ecg[N,512]` plus the metadata. It's saved as `data/windows/{dataset}_{split}.npz`, e.g. `dalia_test.npz`.

## B4. Stage 3: splitting people (`splits.py`)

We split by **person**, never by window. If the same person's windows were in both training and test, the model could memorise that person, and the test score would be a lie. This is called **leakage**.

| Data | Train | Val | Test |
|---|---|---|---|
| DaLiA (15 people) | 10 | 2 | 3 |
| WESAD (15 people) | 10 | 2 | 3 |
| **Wrist total** | **20** | **4** | **6** |
| Each hospital dataset | 80% | 10% | 10% |

- The split uses random seed **42**, so it's identical every time.
- `prepare_data.py` writes the split to **`splits/splits.json`** the first time. After that it is **never regenerated**: commit it to git, and it's our permanent record of who is in the test set.
- If PulseDB arrives later, its split is added without touching the others.

## B5. Stage 4: feeding windows to PyTorch (`data.py`, `augment.py`)

- **`UnpairedWindows`** (normal CycleGAN training): each item is a PPG window plus a *random, unrelated* ECG window. The ECGs are reshuffled every epoch. This is "unpaired" training (A6).
- **`PairedWindows`** (lever 2): each item is a PPG window plus *its own* ECG window.
- **`augment_p`** (lever 3): with this probability, `add_motion_noise` corrupts a hospital PPG window with fake motion:
  - slow wander (0.1–0.5 Hz);
  - 0–3 spikes;
  - sometimes a 0.5–1.5 s section where the signal is weakened.

  This teaches the model to ignore motion before it ever sees wrist data.

## B6. Stage 5: the networks (`models/`)

**`AttentionUNet1d(width_mult)`** is the generator, used for both G_E and G_P.
- **Encoder:** 6 blocks. Each halves the length (stride 2) and uses filters 16 samples long. The channel counts are 64, 128, 256, 512, 512, 512 times `width_mult`.
- **Decoder:** mirrors the encoder, doubling the length each step, with an attention gate on each skip connection.
- **Final layer:** tanh, which outputs −1…+1.
- **`width_mult` = 0.5** halves every layer's channels. That makes the model about 4× smaller (7.5 million weights instead of 30 million), so it fits our GPU budget.

**`TimeDiscriminator`:** 4 convolution blocks on the waveform, then a final convolution. It outputs a row of 31 scores, each judging one stretch of the window. This is called a "patch" discriminator.

**`FreqDiscriminator`:** first computes `log_stft` (the 128×128 spectrogram, on a log scale), then 4 2-D convolution blocks. It outputs an 8×8 grid of scores.

**Normalisation:** we use `GroupNorm(1, C)`, which is mathematically the paper's "layer norm" over channels and time. It keeps the numbers inside the network in a sensible range so training is stable.

## B7. Stage 6: one training step, line by line (`trainer.py → train_step`)

This is the heart of the GAN. One call processes one batch of 128 PPG and 128 ECG windows.

**Part 1: train the generators** (the discriminators are frozen, so they don't change).

```python
fake_ecg = G_E(ppg)                    # forge ECGs from real PPGs
fake_ppg = G_P(ecg)                    # forge PPGs from real ECGs
adv_t = mse(D_tE(fake_ecg), 1) + mse(D_tP(fake_ppg), 1)   # "time judges, please say REAL (1)"
adv_f = same with the frequency judges
cyc   = |G_P(fake_ecg) - ppg| + |G_E(fake_ppg) - ecg|      # round-trip error (L1 = average absolute difference)
paired_l1 = |fake_ecg - ecg|           # only if paired training is on
g_total = 3*adv_t + 1*adv_f + 30*cyc + paired*paired_l1
g_total.backward(); opt_G.step()       # nudge both generators to lower g_total
```

**Part 2: train the discriminators** on the fakes just made. `.detach()` means "don't send this lesson back into the generators".

```python
d_t = ½[mse(D_tE(real ecg),1) + mse(D_tE(fake_ecg),0)] + same for D_tP   # real→1, fake→0
d_f = same with the frequency judges
d_total = d_t + d_f
d_total.backward(); opt_D.step()
```

**AMP (automatic mixed precision):** on a GPU, some maths runs in 16-bit numbers instead of 32-bit, which is about 2× faster. A **GradScaler** prevents tiny numbers rounding to zero. You don't need to touch it.

## B8. Stage 7: the training loop, checkpoints and logs (`trainer.py → fit`)

What happens in each epoch:
1. Shuffle and load the training windows in batches, then run `train_step` on every batch.
2. **Validate:** run G_E on all **validation** windows, measure HR from the generated ECG against the real ECG, and compute **`val_hr_mae`**. This is how we judge progress. The test set is never used here; the code refuses configs that name a `_test` set.
3. **Save checkpoints** into the `--ckpt` folder:
   - **`best.pt`:** the model from the epoch with the lowest `val_hr_mae` so far. **This is the model we use.**
   - **`last.pt`:** the latest state. It includes the optimizers and the random-number state, so training can **resume** exactly where it stopped.
   - `best.pt` is written first, so a crash between the two saves can't lose the best model.
4. **Write one row to `log.csv`:**

| Column | Meaning | Healthy pattern |
|---|---|---|
| `epoch` | 0, 1, 2, … | |
| `g_total` | Generator's total loss | Falls early, then wobbles. GANs never smoothly hit zero |
| `d_total`, `d_t`, `d_f` | Discriminator losses | Stay roughly between 0.1 and 0.5. **Near 0** means the judge always wins (bad). **Stuck at exactly 0.25 for both outputs** means the judge learned nothing |
| `adv_t`, `adv_f` | How strongly the judges catch the fakes | Moderate, around 0.2–1 |
| `cyc` | Round-trip error | Should fall steadily. If it doesn't, something is wrong |
| `paired_l1` | Direct ECG error | 0 unless paired training is on |
| `val_hr_mae` | Validation HR error in bpm | **Should fall.** It's our main progress number |
| `failure_rate` | Fraction of validation windows with no detectable beats | Should fall toward ~0. High early on is normal |
| `lr` | Current learning rate | Constant, then shrinks linearly to 0 after `decay_start_epoch` |
| `elapsed_hours` | GPU time used so far (across resumes) | Must stay ≤ `max_hours` |

5. **Stop conditions:**
   - all epochs are done;
   - `elapsed_hours ≥ max_hours` (6 h);
   - `patience` epochs pass without a better `val_hr_mae` (if set);
   - the loss becomes NaN or infinite ("diverged"). In that case it saves and stops with an error.

**`--mirror DIR`** copies `best.pt`, `last.pt` and `log.csv` to a **persistent** folder (Google Drive) after every epoch. Kaggle and Colab erase their working folder when a session ends, so **always use `--mirror`.**

**`--resume`** continues from `last.pt`. If the local one is gone but the mirror has it, it's copied back first. Without `--resume`, an existing `last.pt` causes an error, which protects you from overwriting a run by accident.

## B9. Stage 8: evaluation and the verdict (`evaluate.py`, `scripts/evaluate.py`)

`scripts/evaluate.py` does the following:
1. Loads `G_E` from a checkpoint. It refuses checkpoints without `G_E`.
2. Checks that every requested set exists and isn't empty. It refuses otherwise, so a verdict can never silently come from fewer subjects.
3. Generates an ECG for every window.
4. For segment lengths of **4, 8 and 16 s**, glues consecutive windows into segments. It uses **one shared segment index**, so the generated ECG, real ECG and PPG cover exactly the same seconds.
5. Computes the HR of each segment from the generated ECG, the PPG and the real ECG, then the MAE of each method against the real ECG.
6. Writes these files into `--out`:

| File | Contents |
|---|---|
| `summary.json` | The **verdict** (PASS/FAIL at 4/8/16 s), HR table, subjects and windows per dataset, quality-filter counts, low-motion threshold and coverage |
| `hr.csv` | **Primary table:** MAE, failure rate and number of segments for `gen_ecg` vs `ppg` at each length |
| `hr_per_subject.csv` | The same per person. Check that one easy subject isn't carrying the result |
| `waveform.csv` | RMSE / PRD / Fréchet distance overall, per dataset and per subject |
| `by_activity.csv` | HR error per activity (sitting, walking, cycling, …), from DaLiA |
| `by_age_group.csv` | HR error per age group (`<18`, `18–40`, `40–65`, `65+`). Useful on hospital-test |
| `low_motion.csv` | HR error only on calm windows, with `coverage_pct`. **Secondary only** |
| `overlay_<dataset>.png` | Best, median and worst generated vs real ECG examples |
| `spectrogram.png` | Real vs generated spectrogram for one median window |
| `hr_bars.png` | Bar chart: generated ECG vs PPG error at 4/8/16 s |

**The low-motion threshold** comes from `--motion-from dalia_train`: the 90th percentile of motion during "sitting" in **training** subjects. The script refuses non-train sets here, so test data can't leak into the threshold.

## B10. Every config field explained (`configs/*.yaml`)

| Field | E1 value | Meaning |
|---|---|---|
| `name` | `e1` | Label printed in logs |
| `train_sets` | `[bidmc_train, capno_train, pulsedb_train]` | Window files to train on. Names are `{dataset}_{split}` |
| `val_sets` | `[bidmc_val, capno_val, pulsedb_val]` | Window files used to pick `best.pt` |
| `paired` | `false` | `true` = PairedWindows + paired L1. Requires `loss.paired > 0` |
| `init_from` | `null` | Checkpoint to start from (fine-tuning). The `--init-from` flag overrides it |
| `epochs` | `15` | Total epochs |
| `decay_start_epoch` | `10` | Epoch where the learning rate starts shrinking to 0 |
| `batch_size` | `128` | Windows per step |
| `lr` | `1.0e-4` | Learning rate |
| `width_mult` | `0.5` | Model size multiplier |
| `loss` | `{alpha: 3, beta: 1, lam: 30, paired: 0}` | Loss weights (A7) |
| `use_freq_disc` | `true` | `false` removes the frequency judges (E5) |
| `augment_p` | `0.0` | Probability of fake motion noise (lever 3: 0.5) |
| `max_hours` | `6.0` | GPU-hour budget, cumulative across resumes |
| `amp` | `true` | Mixed precision on GPU |
| `max_subjects_per_set` | `null` | Limit training people, e.g. `{dalia_train: 3, wesad_train: 2}` for E2-small |
| `num_workers` | `2` | Background processes that load data |
| `seed` | `42` | Makes runs repeatable |
| `patience` | `null` | Stop early after N epochs without improvement |

## B11. The safety guards (errors that are there on purpose)

If you see one of these, the code is protecting you. Don't "work around" it.

| Error message contains | What it means | What to do |
|---|---|---|
| `test sets are never used for training or tuning` | A config names a `*_test` set | Remove it. Test sets are only for `evaluate.py` |
| `paired: true needs loss.paired > 0` | Paired training without a paired loss would do nothing | Set `loss: {..., paired: 10.0}` |
| `last.pt exists` / FileExistsError | You're about to overwrite a run | Add `--resume`, or use a new `--ckpt` folder |
| `missing` / `empty` set | A window file doesn't exist or has 0 windows | Check `prepare_data` ran and the names are right |
| `subjects missing from splits.json` | Data contains people not in the saved split | You probably changed the raw data. Don't regenerate splits; investigate |
| `wrist dataset needs exactly 15 subjects` | DaLiA/WESAD only partly loaded | Fix the download (all 15 `S*/S*.pkl`) |
| `unrecognised PulseDB Subject layout … verify per plan Task 5 Step 1` | Our PulseDB guess was wrong | See C2 |
| `no G_E in checkpoint` | Wrong file given to evaluate | Use `best.pt` from a training run |
| `diverged` / non-finite loss | Training blew up | See Part D |

---

# Part C — The roadmap to the final product

**Roles** (from the design):
- **Person A owns data + evaluation:** C1–C3, all evaluation runs, the tables and figures.
- **Person B owns model + training:** C4–C7 training runs, configs, the log.csv checks.

**Both** must be able to explain everything. Each Friday, each person explains their week's part to the other in 10 minutes without notes.

## C0. Accounts and one-time setup (both, day 1, ~1 hour)

1. **GitHub:** the repo `kahmedbscs25seecs-bot/ppg2ecg`. It is **public while we work** (so Kaggle/Colab can clone it with no token) and gets switched back to private when the project is finished (*Settings → General → Danger Zone → Change visibility*). Add your partner as a collaborator under *Settings → Collaborators* so they can push. Never commit datasets, checkpoints or keys to it.
2. **Google account with Drive:** about 15 GB free is enough. Create a folder `ppg2ecg/` in Drive. All checkpoints get mirrored here.
3. **Kaggle account:** verify your phone number to unlock GPUs (about 30 GPU-hours per week per account). **Both of you need one**, which gives about 60 GPU-hours per week in total.
4. **Colab:** use it as a backup GPU. It mounts Google Drive easily.
5. **Kaggle API key (Person A only, needed for PulseDB):** PulseDB is hosted on Kaggle, and a script can only download from Kaggle if it proves who you are, just like the GitHub token idea.
   - On kaggle.com: click your profile picture → *Settings* → *API* → **Generate New Token**. Kaggle shows one token starting with `KGAT_` (shown only once, so copy it).
   - In Colab, open the key icon (Secrets) in the left sidebar and add a secret named `KAGGLE_API_TOKEN` with the token as its value, "Notebook access" switched on. (Older accounts with a username + key pair: add `KAGGLE_USERNAME` and `KAGGLE_KEY` instead.)
   - Treat the key like a password: never paste it into a cell or commit it.
6. **No GitHub token is needed while the repo is public.** If you make it private again before the final run, you will need a read-only fine-grained token (*GitHub → Settings → Developer settings → Personal access tokens*), stored as a Kaggle/Colab **Secret** named `GITHUB_TOKEN` and cloned with `https://{tok}@github.com/...`. Never paste a token into a notebook cell or commit it.

**Standard first cell for every Colab notebook:**

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/kahmedbscs25seecs-bot/ppg2ecg.git
%cd ppg2ecg
!pip install -q -e .
import sys; sys.path.insert(0, 'src')   # the repo folder is also named ppg2ecg; make imports find the package in src/
!python -m pytest -q          # should print "193 passed"; takes ~4 min, so only on the first run of a new environment
```

The `sys.path` line matters: without it, `from ppg2ecg.loaders import ...` in a notebook cell fails with "No module named 'ppg2ecg.loaders'", because Python finds the cloned folder `ppg2ecg/` before the real package `ppg2ecg/src/ppg2ecg/`. Scripts run with `!python scripts/...` are not affected.

On Kaggle, use the same `git clone` line. Turn on *Settings → Accelerator → GPU* and *Internet → On*.

## C1. Download the datasets (Person A, days 1–2)

**Easiest way: open the ready notebook** [`notebooks/01_download_data.ipynb` in Colab](https://colab.research.google.com/github/kahmedbscs25seecs-bot/ppg2ecg/blob/main/notebooks/01_download_data.ipynb) and run it top to bottom. It does C1 and C2, with an explanation above every cell. The rest of this section explains what it does.

**One script does all of it:** `scripts/download_data.py`. It downloads each dataset from its official source, puts the files in exactly the folder layout our loaders expect, and skips anything already downloaded (so if Colab disconnects, just run it again).

**Where to put the raw data.** All five datasets need about 8–10 GB once unzipped. Check your free Drive space first:
- **≥ 12 GB free:** use `/content/drive/MyDrive/ppg2ecg/raw`. It survives between sessions, so C3 can be re-run any time.
- **Less:** use `/content/raw` (Colab's own disk, ~70 GB, wiped when the session ends). Then do C2 and C3 **in the same session**. Only the small prepared windows (C3) need to go to Drive.

**The Colab cell** (after the standard first cell from C0):

```python
import os
from google.colab import userdata
os.environ['KAGGLE_API_TOKEN'] = userdata.get('KAGGLE_API_TOKEN')   # secret from C0 step 5
RAW = '/content/drive/MyDrive/ppg2ecg/raw'                        # or '/content/raw', see above
!python scripts/download_data.py --raw {RAW}
```

It takes roughly 15–40 minutes, mostly DaLiA and WESAD. The last lines should be `done: ...` for each dataset and `All requested datasets are in place.` If one fails, re-run with `--only <name>`.

**What it fetches and why, dataset by dataset:**

| Folder | Dataset | Official source | What lands there | Role in the project |
|---|---|---|---|---|
| `bidmc/` | BIDMC | PhysioNet, *BIDMC PPG and Respiration* | 53 ICU patients aged 19–90: `bidmcNN.hea` + `.dat` (8 min of finger PPG + ECG lead II at 125 Hz) and `bidmcNN_Fix.txt` (age, sex) | Hospital pretraining. Mostly older ICU patients |
| `capnobase/` | CapnoBase | Borealis Dataverse, *IEEE TBME Respiratory Rate Benchmark* | 42 `*_8min.mat` files (finger PPG + ECG at 300 Hz) | Hospital pretraining. Ages **1 to 63** (many children), so it widens the age range a lot |
| `PPG_FieldStudy/` | PPG-DaLiA | Univ. Siegen (authors), 2.9 GB zip | `S1/S1.pkl` … `S15/S15.pkl`: 2.5 h per person of **wrist** PPG (Empatica E4, 64 Hz) + chest ECG (700 Hz) + activity labels | Wrist adaptation and the hard-bar test. Daily life: sitting, stairs, cycling, driving… |
| `WESAD/` | WESAD | Univ. Siegen (authors), 2.3 GB zip | `S2/S2.pkl` … `S17/S17.pkl` (no S1, S12) + `S#_readme.txt` (age) | Second wrist dataset, same watch, lab stress study. Mostly sitting, so lower motion |
| `pulsedb/` | PulseDB (VitalDB part) | Kaggle, *PulseDB Supplementary Subsets* | One or more `VitalDB_*_Subset.mat` files of 10-s segments (ECG, PPG, blood pressure at 125 Hz) | The **big** hospital set: thousands of surgical patients, many ages |

Notes on what the script does for you:
- **DaLiA and WESAD:** it extracts only `S#.pkl` (and WESAD's `S#_readme.txt`) and deletes the zip, skipping gigabytes of raw files we never read. Add `--keep-zips` to keep the zips.
- **BIDMC ages:** PhysioNet names the age files `bidmc_csv/bidmc_01_Fix.txt`, but our loader looks for `bidmc01_Fix.txt` next to `bidmc01.hea`. The script saves them under the loader's name, so no manual fix is needed.
- **PulseDB, why Kaggle:** PulseDB's own GitHub page doesn't offer ready-made subset files; you'd have to download ~100 GB of raw segments and run a MATLAB script. The authors published ready VitalDB subsets on Kaggle instead. That means only VitalDB (surgical patients), not the MIMIC ICU half, which is fine for us: BIDMC already gives ICU patients.
- **PulseDB, which file:** by default the script downloads only `VitalDB_AAMI_Test_Subset.mat` (20 MB), just enough for the format check in C2. **After C2 passes**, fetch the big training file (13.8 GB, a few minutes Kaggle→Colab):
  ```python
  !python scripts/download_data.py --raw {RAW} --only pulsedb --pulsedb-files VitalDB_Train_Subset.mat
  ```
  If Drive doesn't have room for it, put `pulsedb/` on `/content/raw` instead. The loader only reads 20 segments from each of up to 800 patients, so it never loads all 13.8 GB into memory. Then delete the 20 MB test file from `pulsedb/` before C3, so the two files' patients aren't mixed.

**Licences (cite all of them in the report):**
- DaLiA: CC BY 4.0 on UCI; the authors' page asks for scientific, non-commercial use with credit.
- WESAD: scientific, non-commercial use with credit.
- BIDMC: ODC-BY (from PhysioNet).
- CapnoBase: cite capnobase.org and the IEEE TBME 2013 paper (Karlen et al.).
- PulseDB VitalDB subsets: CC BY-NC-SA 4.0. CardioGAN's code: non-commercial.

A course project is fine under all of them. **The licences cover the data, which is why data is never committed to the repo** (code can be public, datasets must not be re-shared).

**Check it worked** (counts should be 53, 42, 15, 15 and ≥ 1):

```python
from pathlib import Path
r = Path(RAW)
print(len(list((r/'bidmc').glob('bidmc*.hea'))), len(list((r/'capnobase').glob('*_8min.mat'))),
      len(list((r/'PPG_FieldStudy').glob('S*/S*.pkl'))), len(list((r/'WESAD').glob('S*/S*.pkl'))),
      len(list((r/'pulsedb').glob('*.mat'))))
```

## C2. Verify the two unverified file formats (Person A, day 2, ~1 hour)

**PulseDB** (the field names were guessed). In a notebook:

```python
import h5py
f = h5py.File('/content/drive/MyDrive/ppg2ecg/raw/pulsedb/<one file>.mat', 'r')
f.visit(print)                       # lists every field name
print(f['Subset/Signals'].shape)     # we assumed (N,3,1250) or (1250,3,N)
print(f['Subset/Subject'][...][:5], f['Subset/Subject'].dtype)
```

Compare with the constants under `# VERIFY` at the top of `src/ppg2ecg/loaders/pulsedb.py`:
- **If the names differ:** edit those constants, run `python -m pytest -q tests/test_loaders_hospital.py`, then commit and push.
- **If `Subject` is a list of HDF5 "object references"** (dtype `object`, MATLAB cell strings): the loader will stop with "unrecognised PulseDB Subject layout". You need to add a decoder for that case in `_decode_subjects`. This is a good small task to do with AI help. Ask for "decode MATLAB v7.3 cell-array strings with h5py".
- **If you can't get PulseDB working within 2 hours, use the fallback:**
  1. Delete the `pulsedb` folder from `raw/`.
  2. Remove `pulsedb_train` and `pulsedb_val` from the configs.
  3. Write in the report that hospital data was the smaller set.

**Quick check of all loaders** (it should print 15, 15, 53, 42 and some PulseDB count):

```python
from ppg2ecg.loaders.dalia import load_dalia      # and the same for the others
r = load_dalia('/content/drive/MyDrive/ppg2ecg/raw/PPG_FieldStudy'); print(len(r), r[0].fs_ppg, r[0].age)
```

## C3. Prepare the windows (Person A, day 3, ~1–2 hours of CPU)

```bash
!python scripts/prepare_data.py --raw /content/drive/MyDrive/ppg2ecg/raw --out /content/drive/MyDrive/ppg2ecg/windows
```

**What you should see:**
- `wrote splits for [...]`;
- one `.npz` per dataset and split, e.g. `dalia_train.npz`, `dalia_val.npz`, `dalia_test.npz`, …;
- `quality_log.csv`.

**Then:**
1. **Commit the split.** It was written to `splits/splits.json` inside the cloned repo:
   ```bash
   !git add splits/splits.json && git -c user.name="<you>" -c user.email="<your github noreply email>" commit -m "data: fixed subject splits" && git push
   ```
   From now on this file must never change.
2. **Open `quality_log.csv`** and make a table of windows dropped per dataset and reason, for the report ("how dirty is wrist data?").
3. **Plot a few windows** for the report: raw vs cleaned, hospital vs wrist.
   ```python
   from ppg2ecg.windows import WindowSet; import matplotlib.pyplot as plt
   w = WindowSet.load('/content/drive/MyDrive/ppg2ecg/windows/dalia_train.npz')
   plt.plot(w.ppg[100]); plt.plot(w.ecg[100]); plt.show()
   ```
   The PPG bumps should sit right next to the R-peaks, because they were aligned.
4. **Kaggle only:** upload the `windows/` folder as a **private Kaggle Dataset** named `ppg2ecg-windows`, so Kaggle notebooks can attach it.

## C4. Sanity checks before spending GPU hours (Person B, day 4)

**1. The overfit test (about 20 min).** Can the model memorise a tiny dataset? If it can't, something is broken, and a 6-hour run would be wasted.
1. Make `configs/overfit.yaml`:
   - copy `e1.yaml`;
   - `train_sets: [bidmc_train]`, `val_sets: [bidmc_val]`;
   - `epochs: 30`, `decay_start_epoch: 30`;
   - `max_subjects_per_set: 1`, `batch_size: 32`.
2. Run:
   ```bash
   !python scripts/train.py configs/overfit.yaml --windows <windows dir> --ckpt /content/ck/overfit
   ```
3. **Expect:** `cyc` falls steadily in `log.csv`. Evaluate on `bidmc_train` (not a test set, so `--sets bidmc_train` is allowed here). The overlay PNG should show generated ECG roughly matching real ECG.
4. **If it doesn't:** stop and debug (Part D). Don't launch E1.

**2. The speed test.**
1. Start E1 (next step) and watch how long epoch 0 takes. `log.csv` gets a row after each epoch, with `elapsed_hours`.
2. If 15 epochs × the epoch time is more than 6 h, stop and shrink, **in this order:**
   1. `width_mult: 0.375`;
   2. fewer PulseDB subjects (`max_subjects_per_set: {pulsedb_train: 400}`);
   3. `epochs: 10, decay_start_epoch: 7`.
3. **Write down the final sizes.** They are "deviations from the paper" for the report.

## C5. Experiment E1: hospital only (Person B, days 4–5; Person A evaluates)

```bash
!python scripts/train.py configs/e1.yaml --windows <windows dir> --ckpt /content/ck/e1 --mirror /content/drive/MyDrive/ppg2ecg/ckpt/e1
```

- **If the session dies:** run the same command with `--resume` added. It continues from the mirror.
- **While it runs**, check `log.csv` in Drive every hour against the "Healthy pattern" column in B8.

**When it's done, evaluate** (Person A):

```bash
# hospital test (how good is it where it was trained?)
!python scripts/evaluate.py /content/drive/MyDrive/ppg2ecg/ckpt/e1/best.pt --sets bidmc_test,capno_test,pulsedb_test --windows <windows dir> --out /content/drive/MyDrive/ppg2ecg/results/e1_hospital_test
# wrist VALIDATION (used for decisions)
!python scripts/evaluate.py .../e1/best.pt --sets dalia_val,wesad_val --windows <windows dir> --out .../results/e1_wrist_val --motion-from dalia_train
# wrist TEST, E1 only, to measure the domain-shift gap for the report
!python scripts/evaluate.py .../e1/best.pt --sets dalia_test,wesad_test --windows <windows dir> --out .../results/e1_wrist_test --motion-from dalia_train
```

> **Note on test use:** evaluating E1 on wrist-test is allowed, because E1 is a fixed reference that we never tune based on this number. **Every tuning decision from here on uses wrist-*val* only.**

**Record in `docs/results.md`** (create it):
- a table with experiment, hospital-test RMSE, wrist-test RMSE, and wrist HR MAE generated vs PPG at 4/8/16 s;
- the **sitting-only gap:** from `by_activity.csv` in `e1_wrist_test`, take the "sitting" row and compare it with the hospital-test HR MAE. Sitting removes most motion, so what's left of the gap is mostly the sensor and population difference (mismatches 1+2).

## C6. E2 (main result), E3 and E2-small (Person B, week 3, days 1–3)

Create these files in `configs/`, then commit and push them.

**`configs/e2.yaml`** fine-tunes E1 on the wrist:

```yaml
name: e2
train_sets: [dalia_train, wesad_train]
val_sets: [dalia_val, wesad_val]
paired: false
init_from: null            # given on the command line with --init-from
epochs: 8
decay_start_epoch: 4
batch_size: 128
lr: 1.0e-4
width_mult: 0.5            # MUST equal E1's (or whatever C4 decided)
loss: {alpha: 3.0, beta: 1.0, lam: 30.0, paired: 0.0}
use_freq_disc: true
augment_p: 0.0
max_hours: 6.0
amp: true
max_subjects_per_set: null
num_workers: 2
seed: 42
patience: null
```

Run it:

```bash
!python scripts/train.py configs/e2.yaml --windows <dir> --ckpt /content/ck/e2 --mirror .../ckpt/e2 --init-from /content/drive/MyDrive/ppg2ecg/ckpt/e1/best.pt
```

**`configs/e2_small.yaml`:**
- the same as `e2.yaml`, with `name: e2_small` and `max_subjects_per_set: {dalia_train: 3, wesad_train: 2}`;
- run it only if more than 15 GPU-hours are left this week.

**`configs/e3.yaml`** mixes everything from scratch:
- the same as `e1.yaml`, with `name: e3`;
- `train_sets: [bidmc_train, capno_train, pulsedb_train, dalia_train, wesad_train]`;
- `val_sets: [dalia_val, wesad_val]`, so model selection is about the wrist;
- no `--init-from`.

**Evaluate each on wrist-VAL:**

```bash
!python scripts/evaluate.py .../ckpt/e2/best.pt --sets dalia_val,wesad_val --windows <dir> --out .../results/e2_wrist_val --motion-from dalia_train
```

**Check the hard bar on validation:** open `summary.json → verdict`.
- **PASS at some window length:** great, but still do C7 lever 1 to choose the window length properly.
- **FAIL:** go to C7.

## C7. Improvement levers until we beat the PPG (week 3, days 3–7)

**Rule:** try one lever at a time, in this order. Keep it **only if** wrist-*val* HR MAE (generated ECG) gets lower. Write **every** attempt in `docs/results.md`, including failures; each becomes a slide.

| # | Lever | How | Cost |
|---|---|---|---|
| 1 | **Longer HR window** | Nothing to run. `hr.csv` already has 4/8/16 s rows. Pick the length with the best gen-ECG MAE on val. The PPG baseline automatically uses the same length | 0 GPU |
| 2 | **Paired L1 loss** | `configs/l2_paired.yaml` = `e2.yaml` with `name: l2_paired`, `paired: true`, `loss: {…, paired: 10.0}`. Run with the same `--init-from e1/best.pt` | ~2–4 h |
| 3 | **Motion augmentation** | (a) `l3_pretrain.yaml` = `e1.yaml` with `name: l3_pretrain`, `augment_p: 0.5` (≤ 6 h). (b) Fine-tune from its `best.pt` with the best E2-style config so far | ~6 h + 2–4 h |
| 4 | **Accelerometer gating** | Nothing to run. Read `low_motion.csv` (with `coverage_pct`). **Secondary result only.** It never replaces the all-windows verdict | 0 GPU |
| 5 | **Longer fine-tune** | The best config so far with `epochs: 16, decay_start_epoch: 8, patience: 3` | ~4–6 h |

**Choosing the final model:** the configuration with the lowest wrist-*val* generated-ECG HR MAE, together with its chosen window length.

## C8. The one-time final test (end of week 3)

Run **once**, for the final model only:

```bash
!python scripts/evaluate.py <final best.pt> --sets dalia_test,wesad_test --windows <dir> --out .../results/FINAL_wrist_test --motion-from dalia_train
```

Report exactly what it says:
- the verdict at the window length chosen on validation (all windows);
- `hr.csv`;
- `hr_per_subject.csv`;
- `by_activity.csv`;
- `low_motion.csv` with its coverage.

**If it FAILS, we say so plainly**, with the analysis of why (motion, per subject). Re-running the test after tweaking would be cheating.

## C9. Optional extras: E4 and E5 (week 4, only if the bar is met and GPU time remains)

- **`e4.yaml`:** wrist only from scratch. Like `e3.yaml`, but with `train_sets: [dalia_train, wesad_train]`. It shows what hospital data adds.
- **`e5.yaml`:** the final config with `use_freq_disc: false`. It shows what the frequency judge adds.
- Evaluate both on wrist-test **only as ablations of already-fixed designs.** Don't use them to change the final model.

## C10. Report, slides and rehearsal (week 4)

**Report outline** (`docs/report.md`, exported to PDF):
1. **Problem and motivation:** cheap ECG from watches; the heart-rate accuracy problem.
2. **Background:** ECG and PPG (A2); GAN, CycleGAN and CardioGAN (A5–A7), with a diagram.
3. **Data:** the 5 datasets (table with counts, rates and licences); the four mismatches (A3); the quality-log table.
4. **Method:** the preprocessing steps (B3), splits (B4) and model (B6).
   - **Deviations from the paper:** LSGAN loss; GroupNorm; `width_mult` and epochs from C4; the PulseDB subset or fallback.
5. **Experiments:** E1, E2, E3, (E2-small) and the levers, as a table of what changed and why.
6. **Results:**
   - the verdict first;
   - then the HR tables;
   - waveform metrics;
   - breakdowns (age, activity, sitting-only gap);
   - per-subject results;
   - comparison with CardioGAN's published numbers (DaLiA 8.3, WESAD 8.6 bpm). Note that their splits differ.
7. **Limitations:**
   - We can't separate the light effect from the population effect.
   - There are no elderly wrist subjects.
   - The data is mostly normal rhythm, so this is not diagnostic.
   - BIDMC/PulseDB may share patients (both come from MIMIC).
   - DaLiA/WESAD volunteers may overlap.
   - The PPG band-pass starts at 1 Hz, which may hurt very low heart rates.
8. **Future work:** domain adaptation without wrist ECG (approach C); on-watch deployment.

**Slides** (about 15):
- **Person A presents:** data, mismatches, preprocessing, evaluation and fairness.
- **Person B presents:** GAN, model, training, levers.
- **Demo figure:** wrist PPG in → generated ECG vs real ECG, plus the HR bar chart.

**Rehearse twice.** Each person answers 5 questions from Part F about the *other* person's half.

## C11. Day-by-day calendar (4 weeks from today)

| Week | Days | Person A (data + evaluation) | Person B (model + training) | Deliverable |
|---|---|---|---|---|
| 1 | 1 | C0 setup, start the downloads | C0 setup; read A4–A7 and the CardioGAN paper | Both can run the tests in Colab |
| 1 | 2 | C1 finish; C2 PulseDB check | Read B5–B8; sketch the GAN diagram for the slides | Loaders print the right counts |
| 1 | 3 | C3 prepare; commit splits; quality table | Write the overfit config | Window files + `splits.json` in git |
| 1 | 4–5 | Plots of raw vs clean signals | C4 overfit + speed test; launch E1 | E1 running, `log.csv` healthy |
| 1 | Fri | Explain data and preprocessing to B | Explain the GAN and the training step to A | |
| 2 | 1–2 | Evaluate E1 (C5); start `results.md` | E1 finishes or resumes; write the E2/E3 configs | E1 results + sitting-only gap |
| 2 | 3–5 | Report sections 1–3 draft | Launch E2, then E3 | E2 val verdict |
| 2 | Fri | Explain the metrics and the hard-bar rules | Explain fine-tuning vs mixing | |
| 3 | 1–3 | Evaluate E2/E3; lever 1 and lever 4 analysis | E2-small (if quota); lever 2 | Lever table |
| 3 | 4–6 | Evaluate levers; failure-case figures | Levers 3 and 5 | Final model chosen on val |
| 3 | 7 | **C8 final test (once)** | | FINAL results |
| 4 | 1–3 | Report sections 3, 6, 7 | Report sections 4, 5; (C9 extras if bar met) | Report draft |
| 4 | 4–5 | Slides (data + evaluation) | Slides (model + training) | Slides |
| 4 | 6–7 | Rehearsal ×2 with Part F questions | Rehearsal ×2 | Ready to present |

**GPU budget check:** E1 6 h + E2 3 h + E3 6 h + levers about 15 h, roughly 30 h total. That fits in one week of two Kaggle accounts, so there's slack for re-runs.

---

# Part D — Troubleshooting

**Training problems** (read `log.csv`):

| Symptom | Likely cause | What to do |
|---|---|---|
| `cyc` doesn't fall in the first 2–3 epochs | Bad data, or an lr that's too high | Re-check the C3 plots (are the windows sensible?). Try `lr: 5.0e-5` |
| `d_total` goes to ~0 and `adv_t` grows large | The discriminators are too strong; the generators get no useful signal | Normal for a bit. If it lasts more than 3 epochs, use a smaller `width_mult` for D (ask for help) or lower `beta`/`alpha` |
| Run stops: "diverged" / non-finite loss | Numerical blow-up (sometimes AMP) | Restart from `best.pt` with `--init-from`, in a **new** `--ckpt` folder. Try `amp: false`. **Don't** `--resume` from `last.pt`: it holds the blown-up weights |
| `val_hr_mae` falls then rises | Overfitting | That's fine: `best.pt` keeps the best epoch. Use `patience: 3` next time |
| `failure_rate` stays near 1.0 | The generated ECG has no detectable R-peaks | Look at the overlay PNGs. Usually the model needs more epochs, or paired L1 (lever 2) |
| Session died | Kaggle/Colab limit | Run the same command plus `--resume` (with `--mirror`) |
| "exceeded max_hours" on resume | The budget is cumulative | Raise `max_hours` in the YAML **deliberately**, and note it |
| A Drive copy error stops training | Google Drive hiccup | Re-run with `--resume`. Nothing is lost |

**Data and environment problems:**

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: ppg2ecg` | Run `pip install -e .` inside the cloned folder |
| `pip` conflicts with Kaggle's packages | The ranges are loose. Only neurokit2 is fixed at 0.3.0. If something still clashes, `pip install neurokit2==0.3.0` first, then `pip install -e . --no-deps` |
| `prepare_data` "subjects missing from splits.json" | The raw data changed since the split was made. Don't delete the split; find out what changed |
| Very slow `prepare_data` | It's normal for it to take tens of minutes. Run it on Colab CPU, not your PC |
| `MemoryError` in prepare | Too much PulseDB loaded at once. Reduce `max_subjects` in `load_pulsedb` (default 800 → 400) |

**Known small issues (not fixed, all harmless for normal use):**
- After a divergence, resume from `best.pt` (see above), not `last.pt`.
- If you reuse a mirror folder for a *new* run without `--resume`, an old `best.pt` may sit there until the new run improves. **Use a fresh mirror folder per run.**
- If `prepare_data` fails halfway, `quality_log.csv` may be stale. Re-run it fully.

---

# Part E — Glossary

| Term | Meaning |
|---|---|
| **Adam** | The optimizer: the rule for nudging weights |
| **AMP** | Automatic mixed precision: faster GPU maths with 16-bit numbers |
| **Attention gate** | A learned 0–1 mask on a U-Net skip connection |
| **Augmentation** | Artificially changing training examples (adding fake motion) to make the model robust |
| **Band-pass filter** | Keeps only frequencies within a range |
| **Batch / step / epoch** | A group of examples / one update / one pass over all data |
| **bpm** | Beats per minute |
| **Carry-forward imputation** | Replacing a failed HR estimate with the previous valid one for the same person |
| **Checkpoint (`.pt`)** | A saved model (and optimizer) state |
| **CycleGAN** | Two generators plus cycle consistency; learns without paired data |
| **Discriminator** | The network that judges real vs fake |
| **Domain shift** | A performance drop when the data at use time differs from the training data |
| **Fine-tuning** | Continuing training from already-trained weights on new data |
| **Fréchet distance** | A curve-shape distance |
| **Generator** | The network that produces signals |
| **Hard bar** | Our success test: gen-ECG HR MAE < PPG HR MAE on wrist-test |
| **L1 loss** | Average absolute difference |
| **Leakage** | Test information sneaking into training or tuning; it invalidates results |
| **LSGAN** | A least-squares GAN loss (score targets 1 = real, 0 = fake) |
| **MAE** | Mean absolute error |
| **Motion artefact** | Signal corruption caused by movement |
| **Overfitting** | Memorising training data instead of learning the pattern |
| **Patch discriminator** | Outputs many scores, one per region, instead of one |
| **PRD** | Percent root-mean-square difference |
| **Pulse arrival time** | The delay from the ECG R-peak to the PPG pulse at the wrist (~0.2–0.3 s) |
| **R-peak** | The tall spike in each ECG heartbeat |
| **RMSE** | Root-mean-square error |
| **Sampling rate (Hz)** | Samples per second |
| **Spectrogram / STFT** | A frequency-over-time picture / the transform that makes it |
| **Split (train/val/test)** | Train: learn. Val: choose settings and the best epoch. Test: final score, used once |
| **tanh** | A function squashing outputs to −1…+1 |
| **U-Net** | An encoder–decoder network with skip connections |
| **Validation** | Checking on held-out data during development |
| **width_mult** | Our model-size multiplier (0.5 = half the channels) |
| **Window** | A 4-second (512-sample) piece of signal |
| **Z-score** | (x − mean) / standard deviation |

---

# Part F — Questions the examiners may ask (with answers)

1. **Why a GAN instead of a normal regression network?** A plain network trained on point-by-point error produces blurry, averaged ECGs when it's unsure. The discriminator punishes unrealistic shapes, so outputs keep sharp R-peaks. We test this claim with E5 and with the lever results.
2. **Why CycleGAN if you have paired data?** We follow CardioGAN, whose design is unpaired. Cycle consistency keeps the beat timing. We still use the pairs to evaluate, and we tested adding a paired loss (lever 2). The CardioGAN paper itself found its paired variant slightly worse.
3. **What does the frequency discriminator add?** It judges the spectrogram, catching fakes with wrong rhythm or harmonics that look fine in time. E5 measures its effect.
4. **Why split by subject?** Otherwise the model could memorise individuals and the test score would be inflated (leakage).
5. **How do you know the test set wasn't used for tuning?** The configs reject `_test` sets in code. The best epoch is picked on validation. The motion threshold comes from training data, also enforced in code. The final test was run once.
6. **Isn't the low-motion number cherry-picking?** It's secondary, always shown with its coverage %, and the verdict uses all windows.
7. **Why could the PPG baseline be unfair?** It isn't. Both use standard detectors (Elgendi for PPG, Hamilton for ECG), the same segments, the same length and the same failure handling.
8. **What's the biggest source of error?** Answer from `by_activity.csv`: usually walking or cycling. Motion corrupts the wrist PPG.
9. **What did hospital data contribute?** Compare E2 vs E4 (if run), or E1's wrist score vs E2's.
10. **Why fine-tune instead of mixing?** Compare E2 vs E3. Answer with the numbers.
11. **Why 4 s windows, and why also 8/16 s for HR?** 4 s follows CardioGAN. HR from a few beats is noisy, and longer windows average it out. Both methods get the same length.
12. **What's the pulse arrival time and why does it matter?** The ~0.25 s delay from the R-peak to the wrist pulse. We remove it so pairs line up, otherwise the paired loss and waveform metrics would be wrong.
13. **What can't your study tell us?** Whether the light type or the patient population causes the gap (they always change together in public data); performance on the elderly (no elderly wrist subjects); arrhythmias (mostly normal rhythm).
14. **Why `width_mult` 0.5, and is that a deviation?** It's needed to fit 6-hour free-GPU runs. Yes, it's documented with the measured epoch time.
15. **What is LSGAN, and why not the paper's loss?** A squared-error GAN loss that's more stable. It's a documented deviation.
16. **How would this run on a real watch?** Future work: a smaller generator, real-time 4 s chunks, and approach C (no wrist ECG needed for training).
17. **What happens if the detector fails on a window?** It's imputed by carry-forward for both methods, and the failure rate is reported.
18. **What does `cyc` mean in your logs?** The round-trip reconstruction error. Falling `cyc` means the generators preserve the input's information.
19. **Why z-score and then min-max?** Z-score per person removes sensor-gain differences between people. Min-max per window fits the generator's −1…+1 output range.
20. **How do you resume after Kaggle kills the session?** Checkpoints are mirrored to Google Drive every epoch. `--resume` restores the weights, optimizer, learning-rate schedule and random state.
