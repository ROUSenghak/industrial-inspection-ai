# Project Plan

This is the reference document for scope, protocol and decisions. Keep it current so a new session or another agent can resume without restarting. Day-to-day status lives in [PROGRESS.md](PROGRESS.md).

Labels used: **[verified]** measured or checked in this project · **[assumption]** believed true but not yet checked · **[decision]** chosen, with the reason · **[open]** still to decide.

## 1. Objective

*Revised 2026-12-12 (user). The earlier objective included normal-reference retrieval, VLM explanations and an optional agent; they are now optional future extensions (§4.3).*

A reliable, reproducible computer vision system for industrial anomaly detection and quality control on MVTec AD that:

1. **detects** defective products with models fitted on normal images only, using three mechanisms: a CNN autoencoder trained from scratch (reconstruction), a PatchCore-style detector (nearest neighbour on pretrained features) and, time permitting, PaDiM (a Gaussian model of pretrained patch features);
2. **localizes** defects with pixel anomaly maps;
3. is **evaluated honestly** on three categories (bottle, metal_nut, transistor), with intervals, per-defect-type results and cost (time, memory, model size);
4. is **stress-tested** under plausible acquisition changes (brightness, contrast, blur, small misalignment);
5. turns scores into **PASS / HUMAN REVIEW / REJECT** with thresholds and conformal p-values calibrated on held-out normal images;
6. is **served** in a simple Streamlit inspection application.

This is a master's-level engineering project, not a research study. It has a budget of about one week from 2026-12-12. A finished, well-understood system takes priority over more methods. Every important choice is explained (problem, mechanism, learned parameters, hyperparameters, alternatives, evidence, limitations) in the notebooks and in the decision log (§6).

## 2. Environment constraints and their consequences

| Resource | Value [verified, Phase 0] | Consequence |
|---|---|---|
| GPU | Varies between restarts: NVIDIA A2 (sm_86) in Phase 0, Tesla T4 (sm_75) since the Phase A run; both 15 GB VRAM, ~2.8 TFLOPS fp32 measured | Good enough for training a small AE and for PatchCore feature extraction. No native bf16 on the T4: use fp32 (or fp16) there. Record the GPU with every timing. |
| CPU | 4-CPU quota (host shows 104 cores) | Set `OMP_NUM_THREADS=4` (done in `scripts/env.sh`). Use DataLoader `num_workers` ≤ 3. Use exact k-NN on GPU (torch) or FAISS-CPU with small banks. |
| RAM | 16 GiB container limit | Memory banks must fit: subsample with a coreset; avoid holding all features in float64. |
| Persistent disk | `~/work`: 9.8 GB | Keep only code, data and current artifacts here. Venv, uv cache and model weights live on the ephemeral container disk. |
| Ephemeral disk | ~4.6 TB free container overlay | Used for venv, caches and HF weights; lost on restart. |
| Software | Python 3.12.3 (system, via uv), torch 2.15.0+cu134, torchvision 0.29.2+cu134, driver CUDA 13.4 | Locked in `uv.lock`. |
| Network | PyPI, download.pytorch.org, Hugging Face, GitHub, MVTec page reachable | Dataset and models can be downloaded when needed. |
| S3 | Credentials injected; **bucket path not configured** | [open] Bucket and prefix needed before syncing artifacts. |

Memory-bank sizing for PatchCore [verified, Phase B]: 167 `fit` images × 32×32 patches (256 px input) × 1536-d float32 = 171,008 patches ≈ 1.05 GB before subsampling; the 10% coreset is 17,101 patches = 100 MiB. Peak GPU memory while fitting: 2.1 GB.

## 3. Data protocol (leakage prevention)

Official MVTec AD splits per category: `train/good` (normal only), and `test/good` plus `test/<defect_type>` with ground-truth masks.

- **[decision]** `train/good` is split once, with a fixed seed, into **fit** (80%) and **calibration** (20%). The split is saved as a file list under `data/processed/splits/` and committed as a small text or CSV file so it is reproducible.
  - *fit*: AE training, PatchCore memory bank, PaDiM Gaussian parameters, any retrieval index.
  - *calibration*: the normal-score distribution used for thresholds and conformal p-values; AE validation loss for monitoring only. Since `benchmark_v1` no model selection uses it (the bottle baseline AE chose its epoch on it; see §6).
- **[decision]** The official **test** split and its masks are used **only** for final reporting (E1–E4). Never for training, thresholds, hyperparameters or model selection.
- **[decision]** Any retrieval index (optional extension) contains only *fit* images (normal), never test images.
- **What normal-only calibration can and cannot estimate:** with only normal calibration images, we can estimate the **false-alarm rate** (normal parts flagged) for any threshold, e.g. choose τ so that P(score > τ | normal) ≈ 1%. We **cannot** estimate the **miss rate** (defective parts passed), because that requires defective examples. The miss rate is only measured on the test set and reported, never tuned.
- **[open] Labeled development anomalies.** If the upper (REJECT) threshold or a later tuning step needs defective examples, the proposed protocol is to split each category's test set per defect type into a *dev* half and a *final-test* half with a fixed seed, use dev for tuning, and report only on final-test. Limitation: halves an already small test set (bottle has 63 defective and 20 normal test images [verified, Day 1]), so confidence intervals widen and the result is not comparable to published full-test numbers. Default if not decided: normal-only calibration, with no dev split.

## 4. Roadmap

### 4.1 Status of the work done before the revision (2026-12-11)

| Item | Status | Where |
|---|---|---|
| Environment (SSP Cloud, T4/A2, uv lock, recovery script) | ✅ verified | PROGRESS.md, Phase 0 |
| Bottle data, fit/calibration split, EDA | ✅ verified | `01_dataset_exploration.ipynb`, `data/processed/splits/bottle.csv` |
| CNN autoencoder on bottle (then called Phase A) | ✅ image AUROC 0.926, pixel AUROC 0.879 | `results/phaseA_autoencoder_bottle.json`, `artifacts/autoencoder_bottle.pt` |
| PatchCore-style on bottle and E1 (then called Phase B) | ✅ image AUROC 1.000, pixel AUROC 0.987 | `03_patchcore.ipynb`, `results/phaseB_patchcore_bottle.json`, `results/e1_bottle.json` |

The `phaseA_`/`phaseB_` file names refer to the *old* phase letters. They are kept unchanged (03 reads them) and are referred to as the **bottle baseline runs**. They are never overwritten.

### 4.2 Phases (revised 2026-12-12)

| Phase | Day | Deliverable | Done when |
|---|---|---|---|
| **A. Consolidate** ✅ 2026-12-12 | 1 | audit of code/configs/notebooks/results; `02_autoencoder.ipynb` (tensor shapes, parameters, initialization, forward pass, loss, backprop and Adam, loss curves, reconstructions, anomaly maps, failure cases) on the actual bottle baseline | notebook executed end to end and reproduces the saved scores |
| **B. Benchmark, 3 categories** ✅ 2026-12-12 | 1–2 | metal_nut and transistor data and manifests; scripts with `--category`, no-overwrite outputs, latency/memory/size measurements; 3 categories × {AE, PatchCore} with the frozen protocol (§5.1); `04_benchmark.ipynb` (short EDA of the new categories, metrics with CIs, paired differences, per defect type, macro averages, cost, qualitative maps) | all six runs from the frozen protocol; results in `results/benchmark_v1/` |
| **C. PaDiM (time-boxed: 1 day)** ⏭ skipped 2026-12-12 | 3 | explanation of the method first; `models/padim.py` reusing the feature extractor and metrics; `05_padim.ipynb`; added to the benchmark with the same protocol | same metrics as B, or a documented decision to stop |
| **E. Calibration and decisions** ✅ 2026-12-12 | 4 | `inspection/decision/`: empirical thresholds, split-conformal p-values, PASS / REVIEW / REJECT policy; `05_calibration.ipynb` (FPR resolution, uncertainty from small calibration sets, coverage vs review workload, test-set FNR/FPR as reporting only) | E3 table per category and method |
| **D. Robustness** ✅ 2026-12-12 | 5 | predefined transforms (§5.3); paired original vs transformed analysis at the *calibrated* thresholds; `06_robustness.ipynb` | E2 table and failure gallery |
| **F. Application** ✅ 2026-12-12 | 6 | Streamlit app on top of `inspection` modules (preprocess → model → decision → visualization); loads saved artifacts; upload or example images, category and model selection, score, decision, heatmap, suspicious regions, detector comparison, history and feedback, timing. Detector comparison is by switching the detector (no side-by-side view) | runs end to end on the three categories |
| **Wrap-up** ✅ 2026-12-12 | 7 | README results section, final docs, demo script | every number traceable to a results file |

**[decision] E before D** (recommended, 2026-12-12): Phase D measures false alarms and missed defects "at consistent thresholds". Those thresholds are what Phase E defines, so doing E first avoids an ad-hoc threshold in D. The user can reverse this; nothing earlier depends on it.

**Scope cuts if time runs short, in this order:** PaDiM (C) → robustness on all three categories (keep one) → app polish (history, comparison view). Never cut: data protocol, measured results, honest limitations.

### 4.3 Optional future extensions (not scheduled)

Normal-reference retrieval in the app (reuse the frozen backbone on `fit` images; only if it helps the operator); VLM-generated explanations grounded in the map; an agentic workflow. The empty `retrieval` and `multimodal` packages stay as placeholders.

**Simplification policy:** the PatchCore implementation is labeled "PatchCore-style" (256 px, no centre crop, 1536-d features without per-layer projection, no re-weighting), so published numbers are not claimed. The same applies to PaDiM: any departure from the original (backbone, layers, random dimension selection, resolution) is listed next to its results.

## 5. Experiments and protocol

### 5.1 Benchmark protocol `benchmark_v1` [decision, frozen 2026-12-12, before any metal_nut or transistor score was computed]

- **Categories and models:** bottle, metal_nut, transistor; one model per category and method, fitted on that category's `fit` images. This is *category-specific fitting*, not zero-shot generalization.
- **Preprocessing:** 256×256, bilinear + antialias, no crop; masks nearest. AE inputs in [0, 1]; PatchCore inputs ImageNet-standardized.
- **Autoencoder:** Phase A architecture and optimizer (5 stride-2 convs, 8×8×32 code; Adam 1e-3, batch 16, 300 epochs, deterministic), with two changes from the bottle baseline (§6): **cosine decay of the learning rate to 0** over the 300 epochs, and **checkpoint = final epoch** (the baseline kept the best calibration epoch with a constant learning rate). Calibration MSE is logged for the learning curves only and drives no decision.
- **PatchCore-style:** the bottle baseline settings (WideResNet-50-2 layer2+3, 3×3 averaging, 10% greedy coreset on a 128-d projection, seed 42).
- **Scores:** squared error (AE) or NN distance (PatchCore) per pixel, Gaussian σ = 4 px, image score = max of the map.
- **Metrics:** image AUROC and AP with 95% stratified bootstrap CIs (2,000 resamples, image-level, same resamples for paired model differences); pixel AUROC and AP with image-level bootstrap CIs; image AUROC per defect type vs the category's normal test images; macro averages over categories (equal weight). Cost: fit time, inference ms/image at batch 16, single-image latency (p50/p95 over 100 calls after warm-up, preprocessed tensor in, map out on CPU), peak GPU memory during fit and inference, model size (AE parameters and checkpoint; PatchCore bank plus the backbone parameters it uses). The GPU name is recorded with every timing.
- **Status of each category:** bottle test results were already seen and influenced the choice of PatchCore as the main detector, so bottle is **development/exploratory**. metal_nut and transistor are **confirmatory**: their configurations are fixed above, and their results are reported as they come out. Macro averages are given over all three categories and over the two confirmatory ones.
- **Changes after seeing results** create a new protocol version (`benchmark_v2`, …), reported separately, never replacing v1. Any tuning needs a development protocol that does not use the test set (§3).

### 5.2 Experiment list

| ID | Question | Metrics |
|---|---|---|
| E1 | How do reconstruction (AE), nearest-neighbour (PatchCore) and distribution-based (PaDiM) detectors compare across three categories? | image/pixel AUROC and AP with CIs, per defect type, paired differences, macro averages; fit time, latency, GPU memory, model size |
| E2 | Do the detectors stay reliable under plausible acquisition changes? | per transform: change in normal and defective scores (paired), FPR and FNR at the calibrated threshold, pixel AUROC/AP with transformed masks |
| E3 | What do calibrated thresholds and a three-way policy deliver? | FPR on calibration (with its uncertainty) and on test normals; FNR on test defects (reporting only); automatic coverage, review rate, error rates among automatic decisions |
| E4 | Failure cases and efficiency in the app | qualitative gallery; end-to-end latency per image in the app |

*E1 on bottle (2026-12-11) is the bottle part of E1. E2 was "VLM with/without evidence" before the revision.*

### 5.3 Robustness protocol `robustness_v1` [decision, frozen 2026-12-12 in `configs/robustness.yaml` before any perturbed image was scored]

Plausible, mild changes of a fixed inspection station, two levels each, applied to the 256 px **test** images: brightness ×0.8 / ×1.2 (illumination drift), contrast ×0.8 / ×1.2, Gaussian blur σ = 1 / 2 px (slight defocus), rotation 2° / 5° and shift 4 / 8 px right and down (fixture misalignment), Gaussian noise σ = 0.02 / 0.05 on the [0, 1] scale (sensor noise). Geometric changes reflect-pad by 32 px, transform, crop back, and move the masks identically (nearest). Models, calibration scores and the `balanced` policy stay the clean ones. Each transformed image is paired with its original (same images, same bootstrap resamples). Rotation is one direction only (counter-clockwise), a simplification of the ±5° first planned.

### 5.5 Calibration protocol `calibration_v1` [decision, frozen 2026-12-12 in `configs/decision.yaml` before any test decision was computed]

- Scores: the `benchmark_v1` calibration and test image scores. The bottle-baseline AE is excluded (its epoch was selected on calibration).
- p-value $p = (1 + \#\{c_i \ge s\}) / (n + 1)$ over the category's calibration normals. REJECT if $p \le \alpha_{reject}$, HUMAN REVIEW if $p \le \alpha_{review}$, else PASS.
- Policies chosen from the calibration sizes only (n = 42–44, min p ≈ 0.023): `balanced` (0.025 / 0.10, default), `cautious` (0.025 / 0.20), `binary` (0.025 / 0.025).
- Reported on test (reporting only): decision counts, false-reject and not-PASS rates on normals, detection / reject / miss rates on defectives (also per type), review rate, error rate among automatic decisions, all with exact 95% Clopper–Pearson intervals; calibration-side marginal rates and the 95% calibration-conditional bound; beta-binomial exchangeability test of the test normals.

### 5.4 Metric definitions

- **AUROC:** probability that a random defective sample scores higher than a random normal one; threshold-free ranking quality. *Pixel AUROC* applies the same idea to pixels, using the ground-truth masks.
- **AP (average precision):** area under the precision-recall curve. More informative than AUROC when positives are rare, as defective pixels are.
- **FNR:** missed defects / all defects. **FPR:** false alarms / all normal parts.
- **Coverage:** share of parts decided automatically (PASS or REJECT). **Review rate** = 1 − coverage = human workload.
- **Conformal p-value** of a test score *s* against *n* calibration normals: p = (1 + #{calibration scores ≥ s}) / (n + 1). Under exchangeability with the calibration normals, P(p ≤ α | normal) ≤ α. It is **not** a probability that the part is defective.

## 6. Decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-12-11 | Python 3.12 (not the image's 3.14) | widest wheel support for the CV and VLM libraries in later phases |
| 2026-12-11 | torch 2.15.0 + cu134 wheels | match the driver (CUDA 13.4); A2 sm_86 in the arch list |
| 2026-12-11 | uv + `uv.lock`; `requirements.txt` exported | fast, exact rebuilds after restarts |
| 2026-12-11 | venv and caches off `~/work` | CUDA wheels plus cache took 5.5 of 9.8 GB on the volume |
| 2026-12-11 | `OMP_NUM_THREADS` = cgroup CPU quota | measured 14× CPU matmul speedup (20 → 286 GFLOPS) |
| 2026-12-11 | 80/20 fit/calibration split of `train/good` | keep test independent; calibrate thresholds on normals |
| 2026-12-11 | Download per category (bottle first), not the 5 GB archive | 156 MB vs 5.3 GB on a 9.8 GB volume; user confirmed non-commercial use (CC BY-NC-SA 4.0) |
| 2026-12-11 | Split stored as a committed CSV manifest (`data/processed/splits/<category>.csv`) | paths and labels only, no images; every phase reads the same file; tests check it matches the data |
| 2026-12-11 | Default input 256×256, bilinear + antialias, no crop; masks nearest | smallest bottle defect still 375 px at 256; a centre crop could cut rim defects |
| 2026-12-11 | AE score: channel-mean squared error, Gaussian σ=4, image score = max; best epoch by calibration MSE | fixed before scoring the test set; max keeps small defects visible, while a mean would dilute them |
| 2026-12-11 | AUROC/AP in NumPy (sklearn definitions), not a scikit-learn dependency | about 20 lines, checked against sklearn's documented example |
| 2026-12-11 | PatchCore-style settings: WideResNet-50-2 (torchvision IMAGENET1K_V1), layer2+3, 3×3 averaging, 1536-d (no per-layer projection), 10% greedy coreset on a 128-d random projection, σ=4 | paper defaults, fixed before scoring the test set; the coreset was checked on calibration only (image-score rank correlation 0.97 with the full bank) |
| 2026-12-11 | Same image score rule for every detector (max of the smoothed map); no PatchCore neighbourhood re-weighting | E1 then compares representations, not scoring rules |
| 2026-12-11 | PatchCore-style is the main detector of the pipeline; the AE stays as the E1 baseline | bottle: +0.074 image AUROC (paired 95% CI 0.029–0.134), pixel AP 0.77 vs 0.40 |
| 2026-12-11 | Public GitHub repo `ROUSenghak/industrial-inspection-ai`; SSH deploy key scoped to this repo; notebook outputs kept; commits use the GitHub noreply email | user decision (CV visibility); outputs are downscaled MVTec images, shared non-commercially with attribution under CC BY-NC-SA 4.0 |
| 2026-12-11 | Notebook writing, figure and rigour rules in AGENTS.md; ECDFs as the default for small-sample distributions | user preference; no SciPy, and n = 20–42 per group is too small for smooth histograms or KDEs |
| 2026-12-11 | Phase E thresholds are reported with the resolution of 42 calibration normals (about 2.4% FPR step) | measured in `01` §1; a 1% FPR target cannot be verified without about 300 normals |

| 2026-12-12 | Scope revised: three detectors (AE, PatchCore-style, PaDiM time-boxed), robustness, conformal calibration, Streamlit app; retrieval, VLM and agent become optional extensions | user decision; a finished, well-understood system matters more than the number of technologies |
| 2026-12-12 | metal_nut and transistor downloaded per category with the same manifest rule (seed 42, 20%): metal_nut 176 fit / 44 cal / 115 test (22 good); transistor 170 / 43 / 100 (60 good, 10 per defect type) | same protocol as bottle; SHA-256 recorded in `scripts/prepare_data.py` |
| 2026-12-12 | `benchmark_v1` protocol frozen before scoring the new categories (§5.1); bottle is development, metal_nut and transistor confirmatory | bottle's test results already influenced the choice of PatchCore |
| 2026-12-12 | AE in the benchmark: **cosine learning-rate decay to 0 and the final epoch (300)**, instead of a constant rate and the best calibration epoch | selecting by calibration MSE makes the calibration scores depend on the selection, which breaks the exchangeability that split-conformal p-values need (Phase E). The final epoch of a constant-rate run is not a fix: `02` §6 shows epoch-to-epoch fluctuations of about 3% (fit) with spikes up to +45%, and the bottle baseline's epoch 300 is +22.7% above its best calibration MSE. Annealing the rate removes the fluctuation, so the last iterate is well defined without calibration data (standard practice; based on theory and the fit curve, not on any test result). Alternative rejected: a separate selection split, which would take 20% of the 167–176 fit images. Limitations: 300 epochs is not tuned per category; the bottle AE was still improving at 300 |
| 2026-12-12 | Run outputs go to `results/<run>/` and `artifacts/<run>/`; scripts refuse to overwrite an existing result | earlier scripts wrote fixed paths and a re-run would silently replace the bottle baseline |
| 2026-12-12 | Pixel AUROC/AP CIs by image-level bootstrap over binned pixel counts | exact pixel AUROC over ~7M pixels takes about 1 s, too slow for 2,000 resamples. Binning is checked against the exact value in the tests |
| 2026-12-12 | PatchCore-style confirmed as the main detector on the two confirmatory categories | `benchmark_v1`: macro image AUROC 0.963 [0.932, 0.986] vs AE 0.595; every paired difference excludes zero (`results/benchmark_v1/summary.json`) |
| 2026-12-12 | The AE stays in the project as the from-scratch baseline and teaching model (`02`), not as a deployable detector | at chance on metal_nut (0.470 [0.329, 0.614]); weak on transistor (0.719). It remains selectable in the app for comparison only |
| 2026-12-12 | Score-on-defect rate (map maximum within 8 px of the mask) reported next to AUROC | explains failures that AUROC hides: AE on bottle contamination 52%, AE on metal_nut 61% with chance-level AUROC |
| 2026-12-12 | PaDiM (Phase C) skipped | optional deliverable and first in the cut order (§4.2); the core system (calibration, robustness, app) had priority, and a third detector would not change the main conclusions |
| 2026-12-12 | Phase E before D (open decision 6) | D measures decisions at the calibrated thresholds, which E defines |
| 2026-12-12 | Decision layer = split-conformal p-values with a two-level policy; thresholds are the equivalent order statistics (`score_threshold`), not `np.quantile` | finite-sample valid under exchangeability; `np.quantile(cal, 1-α)` gives about twice the nominal false-alarm rate at n ≈ 43 (simulated in `05`) |
| 2026-12-12 | Default policy `balanced`: α_reject = 0.025 (k = 1), α_review = 0.10 (k = 4) | with n = 42–44 no smaller REJECT level is attainable; the review band at k = 4 keeps the marginal not-PASS rate of normals below 10%. Chosen before any test decision |
| 2026-12-12 | Normal-only calibration kept (open decision 3: no labelled dev split) | the policy needs no defective examples; miss rates are reported on test only, never tuned |
| 2026-12-12 | Binomial / Beta / beta-binomial helpers written with `math.lgamma`, no SciPy | about 40 lines, tested against closed forms, published Clopper–Pearson values and Monte Carlo |
| 2026-12-12 | Robustness perturbations act on the 256 px [0, 1] image; geometric ones use reflect padding | avoids constant-colour wedges that a detector would rightly flag; reflection itself is an assumption, checked by the border diagnostic in `06` §4 |
| 2026-12-12 | Border exclusion for PatchCore **not adopted** | `06` §4: 86% of transistor calibration maxima lie in the 16 px border band and interior-only scoring would raise transistor AUROC from 0.929 to 0.994, but the effect was seen on test data; candidate for a future `benchmark_v2` |
| 2026-12-12 | `inspection.inference` (`load_detector`, `inspect`) as the single inference path for app, robustness and latency | one preprocessing and scoring path; the clean re-scoring reproduces `benchmark_v1` within 1e-4 |
| 2026-12-12 | Streamlit app: detectors cached with `st.cache_resource` (WideResNet shared across categories), inspection rerun only when the input changes, map shown on a fixed scale [0, REJECT threshold], overlay above the review threshold, append-only CSV logs in `app/data/` | fast, honest visual scale (a normal part never looks hot by rescaling); the overlay appears exactly when the decision is not PASS; logs need no database |
| 2026-12-12 | App UI refined for demonstration: three tabs (Inspection, Performance, Methodology); blind test samples with ground truth revealed on demand; explicit operator verdict (no preselected answer); numerical colorbar and a score-vs-threshold chart; Performance tab reads the saved result files and recomputes nothing; display helpers in `app/ui.py` | the decision and the localization are what an operator and an interviewer look at first; a preselected verdict biases feedback; showing the saved numbers avoids a second source of truth |
| 2026-12-12 | App runs one warm-up inspection when it loads a detector and reports the cold start separately | the 0.4–0.45 s first-call latency is CUDA / cuDNN initialization, not the model's steady-state cost (38–59 ms after it) |
| 2026-12-12 | Streamlit is the only dependency added | everything else reuses NumPy, PyTorch, Pillow, matplotlib |
| 2026-12-19 | [decision] Offer a private offline walkthrough from the existing notebook and a read-only score replay in Streamlit | Demonstrate a fixed model under three policies without storing model weights on a presentation laptop. Only live inspections can record verdicts. |

## 7. Open decisions

1. **S3 bucket and prefix** for persistent artifacts. `AWS_WORKING_DIRECTORY_PATH` is still empty (checked 2026-12-12). Every artifact can be regenerated deterministically from code, data and manifests in minutes, so this is a convenience, not a blocker. Artifacts on `~/work` survive restarts but not service deletion.
2. ~~Git remote~~: resolved 2026-12-11, public GitHub repo over SSH with a per-repo deploy key (see decision log).
3. ~~Development anomaly protocol~~: resolved 2026-12-12, normal-only calibration (decision log).
4. ~~VLM choice~~: out of scope since 2026-12-12 (optional future extension).
5. ~~Dataset download~~: resolved 2026-12-11, per category (see decision log).
6. ~~Order of Phases D and E~~: resolved 2026-12-12, E first.
7. **Border margin for PatchCore** (`06` §4): a new protocol `benchmark_v2` would be needed; not scheduled.

## 8. Risks

- **Session loss:** mitigated by the lockfile, `setup_env.sh`, Git and S3 sync.
- **S3 session tokens are temporary:** refresh credentials from the Onyxia account page (or restart the service) if access starts failing.
- **Small test sets:** report confidence intervals or bootstrap estimates where useful; avoid over-interpreting small differences.
- **Saturated metrics:** bottle is already perfectly ranked by PatchCore; metal_nut and transistor (and robustness) are where differences can show.
- **Distribution shift:** normal-only calibration says nothing about missed defects or about images from a changed station; Phase D measures a few plausible shifts, and the app must not claim guarantees beyond the calibration assumptions.
- **Time:** PaDiM is time-boxed to one day; the cut order is in §4.2.
