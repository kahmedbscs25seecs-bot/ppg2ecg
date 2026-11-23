# Wrist PPG → ECG with a CardioGAN-style GAN — Design

Date: 2026-11-23 · Team: 2 people · Time: 4 weeks · Course: AI (course submission)

Notation: **[decided]** = the team decided it. **[proposal]** = Claude's call; the team can override it.

---

## 1. Intent and why

Build a model that takes **PPG from a green-light wrist sensor** (the sensor in a smartwatch) and generates the matching **ECG waveform**.

- Hospital recordings (fingertip PPG + ECG from the same patients) are the **main reference**. Wrist PPG is the **weak / dirty target domain**. **[decided]**
- The deliverable is an **AI course submission**: a wrist PPG→ECG model the team can **defend** in front of an audience. **[decided]**
- Equally important: the two team members must **understand how the system works**. They have to explain every stage, including the signals, the GAN, the losses and the results. AI tools may write the code, as long as the team understands the fundamentals. **[decided]**

Success means:
1. A trained model that produces recognisable ECG from **wrist PPG of people it has never seen**.
2. **Hard bar [decided]:** on the wrist-test subjects, heart rate measured from the **generated ECG** has a lower error than heart rate measured **directly from the wrist PPG**, on the same windows. Comparison rules are in §9. If the main E2 model doesn't clear it, week 3 is spent on the improvement levers in §8 until it does.
3. Evidence about the dataset mismatches the team identified (§3), backed by numbers and plots, not just claims.
4. Both members can present and answer questions on any stage.

## 2. Goals, non-goals, anti-goals

**Goals**
- Reimplement a CardioGAN-style model (Sarkar & Etemad, AAAI 2021) and train it with hospital data as the main reference.
- Measure how well it transfers to wrist PPG, and how much wrist data helps.
- Analyse the four mismatches (§3) with experiments: the overall hospital→wrist gap, plus breakdowns that isolate parts of it. Each factor is not proven separately (see §8 note).
- Produce a report, slides and demo plots.

**Non-goals**
- Clinical-grade ECG or arrhythmia diagnosis. Data is mostly normal sinus rhythm; say so explicitly.
- Real-time on-watch deployment, or collecting our own wrist data.
- Using data from a real hospital. Public datasets only. **[decided]**
- Beating the published CardioGAN numbers. Comparing to them is enough.

**Anti-goals** (a failure even if the code runs)
- **Data leakage:** the same person appears in both training and testing. Every split is **by subject**.
- A "black box" the team can't explain. If a component can't be explained, simplify it or cut it.
- Showing only cherry-picked pretty beats. Report average metrics *and* show failure cases.
- **Winning by weakening the baseline:** using a poor PPG peak detector, or a different window length for the PPG baseline. Also: reporting the win only on filtered windows without also showing all windows. Either one makes the "beats PPG" claim indefensible.
- Using CardioGAN's released pretrained weights as "our model". They were trained on DaLiA/WESAD subjects that may overlap our test subjects. Use the weights only as a reference, if at all.

## 3. The mismatches this project is about [decided]

| Mismatch | Hospital side | Wrist side |
|---|---|---|
| Light / measurement | Fingertip, red/IR, **transmitted** through the finger | Wrist, green, **reflected** off the skin (Empatica E4) |
| Population | Patients (ICU / surgery) | Healthy volunteers |
| Age | Wide: children (CapnoBase) to elderly (BIDMC, VitalDB) | Mostly young adults (≈21–55) |
| Conditions (also matters) | Lying still in bed | Daily activities: walking, cycling, stress → **motion artefacts** |

## 4. Data [proposal, built on the "public datasets" decision]

| Role | Dataset | Who | PPG | ECG | Notes |
|---|---|---|---|---|---|
| Hospital, small & clean | **BIDMC** (PhysioNet) | 53 ICU adults, 8 min each | fingertip, 125 Hz | lead II, 125 Hz | Used by CardioGAN; has age |
| Hospital, age range | **CapnoBase** (TBME RR benchmark) | 42 (29 children, 13 adults), 8 min | fingertip, 300 Hz | 300 Hz | Gives the "young" end of the age axis |
| Hospital, **large reference** | **PulseDB** subset (MIMIC-III + VitalDB) | up to 5,361 subjects, 10 s segments | fingertip, 125 Hz | lead II, 125 Hz | Has subject ID + demographics (age complete for VitalDB). Use a **subset** (e.g. 500–1,000 subjects) to fit compute |
| Wrist | **PPG-DaLiA** (UCI, CC BY 4.0) | 15 healthy, ~2.5 h each | E4 BVP, 64 Hz | chest RespiBAN, 700 Hz | Daily activities, so lots of motion |
| Wrist | **WESAD** (non-commercial academic licence) | 15 healthy, ~2 h each | E4 BVP, 64 Hz | chest RespiBAN, 700 Hz | Stress / amusement sessions |

Why PulseDB: BIDMC + CapnoBase are only ~95 people (~13k windows). The wrist sets alone are ~60 h (~60k windows). Without PulseDB, the "vast" hospital reference would actually be *smaller* than the wrist data. That would undercut the project's premise.

The builder must confirm the PulseDB download path and size, and which demographic fields exist for the MIMIC part, before committing to it. **Fallback:** BIDMC + CapnoBase only. State in the report that hospital data was the smaller set.

Data handling: datasets live in Colab/Kaggle storage or Google Drive. **Never commit raw data to git.** Respect each licence (WESAD and the CardioGAN code are non-commercial; a course project is fine). Cite every dataset.

## 5. Splits [proposal — replaces the original "80% + 30%", which added up to 110%]

All splits are **by subject**, and fixed once with a seed. The subject lists are saved to a file and reused by every experiment.

- **Wrist (DaLiA + WESAD = 30 people):** 20 train · 4 validation · **6 test**. Use 3 test subjects from each dataset. The 6 test subjects are **never** used in any training, tuning or fine-tuning. This is the number the presentation is judged on.
- **Hospital (BIDMC, CapnoBase, PulseDB subset):** 80% train · 10% validation · 10% hospital-test, per dataset.
- Validation sets are used for choosing checkpoints and settings. Test sets are touched only for the final numbers.

## 6. Approaches considered

| | Approach | Trade-off | Status |
|---|---|---|---|
| A | Paired conditional GAN (pix2pix-style): pretrain on hospital, fine-tune on wrist | Simplest to explain, clean experiments; less novel | Not chosen. Its experiment structure is reused below |
| **B** | **CardioGAN-style CycleGAN:** attention U-Net generators, time + frequency discriminators, cycle-consistency | Matches published work and is impressive; more parts to understand and defend; unpaired training isn't strictly needed since we have pairs | **Chosen by the team [decided]** |
| C | Domain adaptation, no wrist ECG used in training | Closest to a real watch; research-grade and unstable in 4 weeks | Future-work slide |

Why B still makes sense with paired data: unpaired training is CardioGAN's design. The paper also reports that its *paired* variant did slightly worse. We use the pairing for **evaluation** (and optionally as an extra loss in an ablation, §8).

## 7. Model (follows the CardioGAN paper; numbers are the paper's unless marked)

**Signal pipeline**
1. Resample PPG and ECG to **128 Hz**.
2. Filter. ECG: band-pass ~3–45 Hz. PPG: band-pass ~1–8 Hz.
3. Normalise per person (z-score).
4. Cut into **4 s windows = 512 samples**, 10% overlap. Keep PPG and ECG windows time-aligned (needed for evaluation).
5. Scale each window to [-1, 1].
6. **[proposal]** Quality check: drop windows with flat lines, clipping, or ECG where no R-peaks are found. Log how many windows each dataset loses; it's a good slide about "dirty" wrist data.

**Networks**
- Two generators: G_E (PPG→ECG) and G_P (ECG→PPG). Each is a 1-D **attention U-Net**: 6 down blocks with kernel 16 and stride 2, attention gates on the skip connections, and a tanh output.
- Four discriminators: **time-domain** (on the 512-sample waveform) and **frequency-domain** (on a 128×128 log-STFT spectrogram), one pair for ECG and one for PPG.

**Losses**
- Adversarial loss in time (weight α=3) and frequency (β=1), plus L1 **cycle-consistency** (λ=30). Optimiser: Adam, learning rate 1e-4, constant then linear decay.

**Framework [proposal]:** a **PyTorch** reimplementation. The official code is TensorFlow 2.2, which is old and awkward on current Colab/Kaggle. PyTorch is easier to read line by line, which serves the "understand it" goal. The official repo is the reference to check our code against.

**Compute [proposal]:** Kaggle notebooks (≈30 GPU-hours/week per account, so ~60 h/week with both members) plus Colab as backup. The paper trained ~50 h on a desktop GPU, far beyond our budget, so:
- Keep each training run to **≤ 6 GPU-hours**. Save a checkpoint every epoch and resume when a session dies.
- Scale down as needed: halve the filter counts, use mixed precision, and use fewer epochs or a smaller PulseDB subset. The exact sizing is the builder's call; record it in the report as a deviation from the paper.
- Nothing runs on the team's own PC. Its hypervisor/virtualisation setup is unstable, and no local GPU is assumed.

## 8. Experiments (the "defence")

| # | Train on | Test on | Question it answers |
|---|---|---|---|
| **E1** | Hospital only | Hospital-test **and** wrist-test | How big is the hospital→wrist gap (light, population, motion)? |
| **E2** | Hospital, then **fine-tune** on all 20 wrist-train subjects | Wrist-test | The team's original idea: does hospital pretraining plus wrist data work? **Main result** |
| E2-small *(if time)* | Same as E2, fine-tuned on only 5 wrist-train subjects | Wrist-test | How little wrist data is enough? (Fine-tuning runs are short, so this is cheap) |
| **E3** | Hospital + wrist mixed from the start (as CardioGAN did) | Wrist-test | Is fine-tuning better or worse than mixing? |
| E4 *(if time)* | Wrist only | Wrist-test | What does the hospital data actually add? |
| **E2+** | E2 plus the improvement levers below, applied one at a time | Wrist-test | Which changes get generated-ECG HR below PPG HR? **Final model** = best E2+ on wrist-*validation* |
| E5 *(if time)* | E2 without the frequency discriminator | Wrist-test | Does the frequency discriminator matter? |

**Improvement levers [proposal]** (for the "must beat PPG" bar [decided]). Try them in this order, cheapest first, and keep each one only if it lowers HR error on **wrist-validation**. Record every attempt, including failures; it's good presentation material.
1. **Longer HR window (no training):** stitch consecutive 4 s generated windows and measure HR over 8–16 s. The paper's HR error drops sharply with longer windows. The PPG baseline gets **the same** window length.
2. **Paired L1 loss during wrist fine-tuning:** we have matched PPG/ECG pairs, so add an L1 loss between generated and real ECG next to the GAN losses. Pairs must first be time-aligned: there's a ~0.2–0.3 s pulse-arrival delay between ECG R-peak and PPG pulse. Align per subject by cross-correlation.
3. **Motion augmentation in hospital pretraining:** add realistic motion-like noise (baseline wander, spikes, amplitude drops) to clean hospital PPG, so the model learns to ignore it before it ever sees wrist data.
4. **Accelerometer gating:** use the E4 accelerometer to flag high-motion windows. Report HR on all windows **and** on low-motion windows with the % of time covered. Gating never replaces the all-windows result.
5. **Wrist-heavy fine-tuning:** more epochs / unfreezing more layers on wrist-train, watching wrist-validation for overfitting.

If all levers are exhausted and the bar still isn't met, the report says so plainly, with the best attempt and the analysis of why. Reaching the bar is the target, not something the numbers can be bent to show.

**Breakdowns** (computed from existing test predictions, no extra training):
- **Age:** hospital-test metrics by age group, e.g. <18 / 18–40 / 40–65 / 65+, from CapnoBase/BIDMC/VitalDB ages. Make the point that wrist data has no elderly people, so wrist performance on the elderly is unknown.
- **Motion:** DaLiA test metrics by activity (sitting vs walking vs cycling).
- **Sensor/light gap without motion [proposal]:** E1's wrist-test error on **sitting-only** windows vs its hospital-test error. Motion is mostly removed here, so what's left approximates the light/sensor + population gap. It can't separate light from population (no public dataset has the same people measured both ways). State that as a limitation.

- **Dataset:** per-dataset numbers, so they can be compared with CardioGAN's table.

Note on what counts as evidence **[proposal]**: the overall gap (E1) plus these breakdowns. No extra training runs are spent trying to isolate every factor.

## 9. Evaluation

Compare generated ECG against real ECG on held-out subjects:
- **Waveform:** RMSE, PRD (percent root-mean-square difference) and Fréchet distance. These match the paper, so our numbers are comparable.
- **Heart rate — the hard bar [decided]:** HR error (MAE, BPM) of generated ECG vs HR error of the wrist PPG, both against HR from the real chest ECG. The paper reports PPG ≈ 9.7 vs generated ECG ≈ 2.9 BPM. **Fair-comparison rules [proposal]:**
  - Same wrist-test subjects, same windows, same window length for both.
  - A proper peak detector for each: Elgendi-style for PPG, a standard R-peak detector (e.g. Hamilton / Pan-Tompkins) for ECG.
  - **Primary number = all wrist-test windows.** Filtered or low-motion numbers are secondary and always shown with their coverage %.
  - Report per subject as well as the average, so one easy subject can't carry the result.
- **Visuals:** real vs generated ECG overlays (good and bad examples), and a spectrogram comparison.
- **Reference:** CardioGAN's published per-dataset HR errors (BIDMC 0.7, DaLiA 8.3, WESAD 8.6 BPM). Note that their splits and window lengths differ from ours.

## 10. Plan of work and learning (4 weeks [decided])

Each week ends with something both members can **explain**, not just run.

| Week | Build | Learn / explain |
|---|---|---|
| 1 | Download data, preprocessing pipeline, subject splits, quality checks, plots of raw vs cleaned signals from each dataset | What PPG and ECG measure; transmitted vs reflected PPG; why wrist PPG is noisy; filtering and resampling |
| 2 | PyTorch CardioGAN; overfit a tiny subset as a sanity check; start E1 | GANs, U-Net, attention gates, CycleGAN and cycle-consistency, why a frequency discriminator |
| 3 | E1–E3 and evaluation scripts early in the week; then **E2+ improvement levers until generated-ECG HR beats PPG HR**; breakdowns (E4/E5 only if the bar is already met) | The metrics; reading the results; domain shift and fine-tuning; why each lever should help |
| 4 | Report, slides, rehearsal; buffer for re-runs | Defend each design choice; failure cases; limitations; future work (approach C) |

**[proposal]** Split by ownership so each person can present a half in depth: one owns data + evaluation, the other owns model + training. Each explains their half to the other every week.

## 11. Constraints
- 2 people, 4 weeks (decided), free cloud GPUs only.
- Public datasets only; respect licences; no raw data in git.
- Must be explainable by the team.

## 12. Deliverables
- Code: notebooks/scripts for preprocessing, model, training, evaluation; saved subject split lists.
- Trained checkpoints for E1–E3.
- Report: problem, background, data, mismatches, method, experiments, results, limitations, future work.
- Slides + demo figures (wrist PPG in → generated ECG vs real ECG).

## 13. Left to the builder
- Exact model downsizing and epoch counts to fit the GPU budget.
- PulseDB subset size and selection (balanced across age groups if possible).
- R-peak detector choice, and the exact thresholds for the quality checks.
- Folder/repo layout and tooling.
