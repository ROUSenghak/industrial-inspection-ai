# Project Plan

This is the reference document for scope, protocol and decisions. Keep it current so a new session or another agent can resume without restarting. Day-to-day status lives in [PROGRESS.md](PROGRESS.md).

Labels used: **[verified]** measured or checked in this project · **[assumption]** believed true but not yet checked · **[decision]** chosen, with the reason · **[open]** still to decide.

## 1. Objective

Build a reproducible inspection system on MVTec AD that detects and localizes anomalies, retrieves normal references, produces VLM explanations grounded in visual evidence, and outputs PASS / HUMAN REVIEW / REJECT from calibrated thresholds, served in a Streamlit app.

Budget: 7 days, about 50 hours. Learning and a working, honest system take priority over research novelty.

Categories: **bottle** first (the whole pipeline is validated on it), then **metal_nut** and **transistor**.

## 2. Environment constraints and their consequences

| Resource | Value [verified, Phase 0] | Consequence |
|---|---|---|
| GPU | Varies between restarts: NVIDIA A2 (sm_86) in Phase 0, Tesla T4 (sm_75) since the Phase A run; both 15 GB VRAM, ~2.8 TFLOPS fp32 measured | Good enough for training a small AE and for PatchCore feature extraction. For VLMs: a ~3–8B model in fp16/bf16 or 4-bit; nothing larger (no native bf16 on the T4). Record the GPU with every timing. |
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
  - *fit*: AE training, PatchCore memory bank, retrieval index.
  - *calibration*: AE early stopping and validation loss, the normal-score distribution used for thresholds.
- **[decision]** The official **test** split and its masks are used **only** for final reporting (E1–E4). Never for training, thresholds, hyperparameters or prompt tuning.
- **[decision]** The retrieval index contains only *fit* images (normal), never test images.
- **What normal-only calibration can and cannot estimate:** with only normal calibration images, we can estimate the **false-alarm rate** (normal parts flagged) for any threshold, e.g. choose τ so that P(score > τ | normal) ≈ 1%. We **cannot** estimate the **miss rate** (defective parts passed), because that requires defective examples. The miss rate is only measured on the test set and reported, never tuned.
- **[open] Labeled development anomalies.** If the upper (REJECT) threshold or the VLM prompts need defective examples, the proposed protocol is to split each category's test set per defect type into a *dev* half and a *final-test* half with a fixed seed, use dev for tuning, and report only on final-test. Limitation: halves an already small test set (bottle has 63 defective and 20 normal test images [verified, Day 1]), so confidence intervals widen and the result is not comparable to published full-test numbers. Default if not decided: normal-only calibration, with no dev split.

## 4. Phases and deliverables

| Phase | Day | Deliverable | Done when |
|---|---|---|---|
| 0. Environment | 1 | repo, locked env, diagnostics, smoke tests | ✅ verified (see PROGRESS.md) |
| Data + EDA | 1 | download bottle; `src/inspection/data` (dataset class, split file, transforms); `01_dataset_exploration.ipynb` | split file committed; image/mask stats reported |
| A. CNN autoencoder | 2 | `models/autoencoder.py`, train script, config; `02_autoencoder.ipynb` explaining architecture, loss, scores | ✅ bottle: image AUROC 0.926, pixel AUROC 0.879 (notebook pending) |
| B. PatchCore | 3 | transparent implementation (pretrained WideResNet-50 layer2+3 features, local averaging, greedy coreset, k-NN scoring, upsampled and smoothed maps); `03_patchcore.ipynb` | ✅ bottle: image AUROC 1.000, pixel AUROC 0.987; E1 vs AE in `results/e1_bottle.json` |
| C. Retrieval | 4 | image-level index (global embeddings of *fit* images, FAISS or sklearn); `04_visual_retrieval.ipynb` | top-k normal references returned for any test image |
| E. Decision policy | 4 | two thresholds from calibration scores; coverage and workload analysis | E3 table |
| D. VLM | 5 | model selection note (local vs API: VRAM, latency, license, cost); structured JSON report; image-only vs evidence-supported comparison; `05_multimodal_ai.ipynb` | E2 table on a small, manually reviewed sample |
| F. App | 6 | Streamlit: category, upload, score, heatmap, crop, references, report, decision, feedback, history | runs end to end on bottle |
| Extend + wrap-up | 7 | metal_nut, transistor; `06_evaluation.ipynb`; README results; demo | all results from real runs |
| G. Agent (optional) | — | only if everything above is complete; must be compared to the deterministic pipeline | — |

**Simplification policy:** the PatchCore implementation will be educational and labeled "PatchCore-style" unless the protocol matches the paper (backbone, layers, resolution 224 vs 256/320, coreset ratio, k). Published benchmark numbers are not claimed.

**Scope cuts if time runs short, in this order:** the agent (G), then transistor, then the metal_nut VLM evaluation, then app polish. Never cut: data protocol, real measured metrics, honest limitations.

## 5. Experiments

| ID | Question | Metrics |
|---|---|---|
| E1 | AE vs PatchCore | image AUROC, pixel AUROC, AP (image), training and inference time, VRAM |
| E2 | VLM on image only vs VLM with map, crop and normal reference | defect-type correctness, location correctness, hallucination rate (defect claimed on normal images), abstention rate; manual rubric on a fixed small sample |
| E3 | Binary threshold vs PASS/REVIEW/REJECT | FNR, FPR, precision, recall, F1 (binary); automatic coverage, review rate, and error rates among automatic decisions (three-way) |
| E4 | Efficiency and failure cases | latency per image (p50/p95), peak VRAM, API cost if any; qualitative gallery of failures |

Metric definitions (to be expanded in `06_evaluation.ipynb`):
- **AUROC:** probability that a random defective sample scores higher than a random normal one. Threshold-free ranking quality. *Pixel AUROC* applies the same idea to pixels, using the ground-truth masks.
- **AP (average precision):** area under the precision-recall curve. More informative than AUROC when positives are rare, as defective pixels are.
- **FNR:** missed defects / all defects. **FPR:** false alarms / all normal parts.
- **Coverage:** share of parts decided automatically (PASS or REJECT). **Review rate** = 1 − coverage = human workload.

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

## 7. Open decisions

1. **S3 bucket and prefix** for persistent artifacts (needed before Day 3 checkpoints).
2. ~~Git remote~~: resolved 2026-12-11, public GitHub repo over SSH with a per-repo deploy key (see decision log).
3. **Development anomaly protocol** (section 3): normal-only (default) or a dev/final-test split.
4. **VLM choice** (Day 5): local open model vs API. API calls need explicit approval before any paid usage.
5. ~~Dataset download~~: resolved 2026-12-11, per category (see decision log).

## 8. Risks

- **Session loss:** mitigated by the lockfile, `setup_env.sh`, Git and S3 sync.
- **S3 session tokens are temporary:** refresh credentials from the Onyxia account page (or restart the service) if access starts failing.
- **Small test sets:** report confidence intervals or bootstrap estimates where useful; avoid over-interpreting small differences.
- **VLM hallucination:** structured output with an explicit "insufficient evidence" option; the score-based policy stays authoritative.
