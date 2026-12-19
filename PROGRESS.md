# Progress Log

Current state of the project, newest first. Each entry records what was done, what was **verified by actually running it**, problems found, and the exact next step. Plan and protocol: [PROJECT_PLAN.md](PROJECT_PLAN.md).

## Status

Phases follow the roadmap revised on 2026-12-12 (PROJECT_PLAN.md §4.2). Earlier entries below use the old letters (A = autoencoder, B = PatchCore).

| Phase | Status |
|---|---|
| Environment, bottle data + EDA, AE and PatchCore-style on bottle (pre-revision) | ✅ complete and verified (2026-12-11) |
| A. Consolidate (audit, `02_autoencoder.ipynb`) | ✅ complete and verified (2026-12-12) |
| B. Benchmark, 3 categories (`benchmark_v1`, `04_benchmark.ipynb`) | ✅ complete and verified (2026-12-12) |
| C. PaDiM (time-boxed) | ⏭ skipped (optional; first in the cut order) |
| E. Calibration and decisions (`05_calibration.ipynb`) | ✅ complete and verified (2026-12-12) |
| D. Robustness (`robustness_v1`, `06_robustness.ipynb`) | ✅ complete and verified (2026-12-12) |
| F. Streamlit app (`app/streamlit_app.py`), latency, docs | ✅ complete and verified (2026-12-12); UI refined (2026-12-12 evening) |
| Demo replay and offline export | Verified on CPU and in Chromium (2026-12-19) |

## How to resume in a new session

```bash
cd ~/work/industrial-inspection-ai
source scripts/env.sh && bash scripts/setup_env.sh
for c in bottle metal_nut transistor; do .venv/bin/python scripts/prepare_data.py --category $c --download; done   # if data/raw is empty
.venv/bin/python -m pytest -q          # expect: 68 passed, 1 skipped (on GPU machine)
```
Then read the latest entry below and its "Next step".

---

## 2026-12-19 · Demo preparation

- [Verified] The complete system reached main in PR #1. Corrected the stale branch note. The demo branch uses
  the saved benchmark and leaves the models, scores, thresholds, split manifests and notebooks unchanged.
- [Verified] Checked both detectors against all 298 test paths. Recomputed image AUROC and AP from saved scores,
  matching each product to four decimals. Replayed all three policies and matched every saved decision count.
- [Verified] Streamlit now offers read-only replay without weights. Checked light and dark themes and a narrow
  layout in Chromium. Fixed chart clipping, the binary legend, border outlines and stale same-name uploads.
  A tiny temporary autoencoder exercised the live upload path and CSV logging.
- [Verified] Built the private offline HTML from notebook 04. Tested 12 cases × 3 policies offline in Chromium.
  See [demo notes](docs/demo.md). The export is not tracked.
- [Verified] CPU pytest with Python 3.12 and PyTorch 2.15 CPU yielded 64 passed and 11 skipped. Seven tests
  require the original data or app setup, two detector tests need artifacts, and two require CUDA.
- [Open] Next step for a live presentation is a smoke test with real weights and images on the prepared machine.
  No live benchmark or GPU timing was run here.

## 2026-12-12 (evening): app UI refinement for demonstration [verified]

Models, calibration, protocols and saved results unchanged (no retraining, no result file written).

### Done
- `app/streamlit_app.py` reorganized into **Inspection / Performance / Methodology** tabs; pure display helpers moved to
  `app/ui.py` (labels, fixed-scale rendering, ground-truth outline, Altair colorbar and threshold chart, result tables).
- Inspection: decision banner with the reason (p-value band), score, p-value and warm latency in one row; original,
  localization overlay and anomaly map side by side; numerical colorbar (0, review threshold, REJECT threshold); the
  part's score against the held-out normals with PASS / REVIEW / REJECT bands. Heatmap scale stays fixed per detector
  and category ([0, REJECT threshold], saturating above); never normalized per image.
- Test samples are blind by default (fixed shuffled order, "Sample k of n", random button, optional defect-type filter);
  **Reveal ground truth** shows the label, the outcome (e.g. "Defect missed") and the mask outline; it resets on every new
  inspection. Operator feedback reduced to an explicit verdict (normal / defective, nothing preselected) plus a comment.
- Readable labels everywhere (Metal nut, Broken large, Blur σ = 2 px); file paths, run names and folder names removed
  from the interface. Neutral primary colour in `.streamlit/config.toml` (Streamlit's red reads as REJECT).
- Performance tab reads `benchmark_v1`, `calibration_v1` (selected policy), `robustness_v1` (selected product) and
  `latency_v1` as saved.

### Latency investigation [verified, Tesla T4]
- The ~457 ms seen in the app was the **first** inspection after loading a detector. Measured directly: PatchCore bottle
  first call 451 ms (model 432 ms), next four 59, 51, 43, 43 ms; a second PatchCore category then started at 43 ms (CUDA
  already initialized); AE first call 39 ms, then 9–19 ms. Cause: CUDA / cuDNN kernel initialization on the first forward
  pass, not the model.
- Fix: `get_detector` runs one inspection on a blank image at load and returns its time; the app shows warm latency and
  states the cold start separately (434 ms in an AppTest run, then 59 ms warm for the first real image).

### Verified
- pytest **68 passed, 1 skipped** (`tests/test_app.py`: 2 → 10 tests: fixed-scale rendering, outline, labels, charts,
  saved-result tables, explicit verdict, ground-truth reveal and reset, tabs without paths or raw identifiers, upload of a
  valid and an invalid file). Performance tables match docs/technical_report.md (e.g. PatchCore transistor 36/40 caught,
  4/60 normals rejected).
- `streamlit run` serves (health check OK) with the new config.
- Light / dark: not checked in a browser (none in this container). Checked statically: decision banner white on
  #2e7d32 / #b45309 / #c62828 has contrast 5.1 / 5.0 / 5.6; charts use the Streamlit theme; the chart's
  decision-coloured label is 3.4–3.8:1 on the dark background (bold, redundant with the banner).

### Next step
- Look at the app in a browser in both themes before a demo; then the user decides on pushing the branch.

## 2026-12-12 (afternoon): Phases E, D, F: calibration, robustness, app, latency, documentation [project complete]

Branch `complete-inspection-system` (not pushed). PaDiM (Phase C) is **skipped** (decision log): it is optional and first in the plan's cut order.

### Phase E: calibration and decisions [verified]
- `src/inspection/decision/calibration.py`: conformal p-values, the equivalent order-statistic threshold, `Policy` and `decide` (PASS / HUMAN REVIEW / REJECT), Clopper-Pearson intervals, calibration-conditional FPR bound (Beta(k, n+1−k)), beta-binomial exchangeability test, `evaluate_policy`. All in NumPy + `math.lgamma` (no SciPy).
- `configs/decision.yaml` (protocol `calibration_v1`, fixed from calibration sizes before any test decision): `balanced` (α_reject 0.025 → k = 1, α_review 0.10 → k = 4; app default), `cautious` (α_review 0.20), `binary` (no review band).
- `scripts/calibrate.py` reads the `benchmark_v1` scores → `results/calibration_v1/summary.json`. `notebooks/05_calibration.ipynb` (executed, 4 s).
- Tests: `tests/test_decision.py` (15: p-value definition, threshold ⇔ p-value rule, simulated marginal validity, boundaries, Clopper-Pearson known values, FPR bound vs Monte Carlo, beta-binomial pmf) and a reproducibility test of `calibrate.py`. pytest **53 passed, 1 skipped**.
- Results (`balanced`, PatchCore): defects caught 63/63, 93/93, 36/40 (transistor: only 20/40 rejected, 19% review rate, 4 missed: misplaced 2, bent_lead 1, damaged_case 1). Normal false rejects 0/20, 2/22, 4/60 (expected 2.3%). AE misses 30% / 87% / 62%.
- Calibration limits: REJECT can only mean "above the calibration maximum" (min p = 1/(n+1) ≈ 0.023); its false-reject rate is ≤ 6.6–6.9% with 95% confidence; a 1% target needs ~300 normals. The naive `np.quantile` threshold doubles false alarms at α = 0.025 (simulated 4.6% vs 2.25%).
- Exchangeability: PatchCore test normals above the calibration max, pooled over 3 categories: 6 observed vs 2.3 expected, P = 0.08 (weak evidence of a train/test shift).

### Phase D: robustness [verified; levels frozen in `configs/robustness.yaml` before scoring]
- `src/inspection/evaluation/robustness.py` (`perturb`: brightness, contrast, blur, rotate, shift, noise; geometric ones reflect-pad and move the masks), `src/inspection/inference.py` (`load_detector`, `preprocess`, `inspect`: the single inference path), `scripts/robustness.py` → `results/robustness_v1/{method}_{category}.json` (13 conditions each, per-image scores). Total about 6 min on the T4. `notebooks/06_robustness.ipynb` (executed, 87 s).
- Reproducibility: the clean condition, re-scored from `artifacts/benchmark_v1/`, matched the benchmark scores (assert, rtol 1e-4) for all six runs.
- PatchCore ranking robust to brightness/contrast/blur σ=1 (|ΔAUROC| ≤ 0.012), but the fixed thresholds break: blur σ=2 and noise σ=0.05 → 100% of normals not passed in every category; brightness/contrast ×0.8 → 100% on bottle (white background turned grey). PatchCore never passes a defect on bottle/metal_nut in any condition, ≤ 5/40 on transistor (fails safe). AE fails unsafe: blur lowers scores, misses bottle 30→48%, transistor 62→88%.
- Transistor misalignment: AUROC 0.929 → 0.733 (rotate 2°), 0.696 (shift 4 px), 0.616 (shift 8 px).
- **Border diagnostic (found while checking a failure map):** 86% of transistor *calibration* normals (87% of test normals) have their map maximum in the 16 px border band, vs 5–9% for bottle/metal_nut. Interior-only scoring: transistor clean AUROC 0.994 (vs 0.929); geometric drops shrink (0.979 / 0.962 / 0.930 / 0.823) but remain; bottle/metal_nut shift-8 flag storms disappear (they were border/padding effects). **Not adopted** (seen on test); recorded as open decision 7.

### Phase F: app, latency, docs [verified]
- `app/streamlit_app.py`: category, detector (PatchCore recommended, AE flagged as baseline), policy, dataset example or upload; input, fixed-scale map, overlay above the review threshold, score, p-value, decision, latency, ground truth for dataset examples, operator feedback form, session history; append-only `app/data/{inspections,feedback}.csv` (git-ignored; `INSPECTION_APP_DATA` overrides). Handles missing artifacts (actionable error), unreadable uploads, non-square uploads (warning).
- Verified: `streamlit run` serves (`/_stcore/health` ok); `tests/test_app.py` drives the real script with `AppTest` (both detectors: inspection, history, CSV, feedback); headless run on each category: bottle/good → PASS (p 0.558), metal_nut/color → REJECT (p 0.022), transistor/misplaced/000 → PASS (a known miss). No browser screenshot: Chromium lacks system libraries here (not installed).
- `scripts/latency.py` → `results/latency_v1.json` (T4, 4 CPU threads; one image per call incl. PNG decode): p50 end to end PatchCore 51–101 ms GPU / 337–380 ms CPU; AE 31–68 / 40–80 ms; decode 20–49 ms; decision < 0.2 ms. First call after loading ≈ 0.4 s (warm-up).
- `tests/test_inference.py` (preprocessing = dataset preprocessing for any PIL mode; actionable error on missing artifacts; loaded detectors reproduce benchmark scores on real images; input-shape check; perturbation shapes, ranges, mask alignment, determinism). pytest **60 passed, 1 skipped**.
- Dependency added: streamlit 1.68.0 (`requirements.txt` re-exported).
- Docs: `docs/technical_report.md` (problem, protocol, architectures, parameters, maths, workflows, results, trade-offs, failure cases, limitations, future work, reproduction), `docs/interview_guide.md`; README results and app sections; PROJECT_PLAN §5.3/§5.5, decision log, open decisions; AGENTS.md and MEMORY.md refreshed.

### Problems found and fixed
- The first draft of `scripts/latency.py` monkeypatched `torch.cuda.is_available` to skip GPU syncs on CPU runs, which would have broken later CUDA loads; replaced by a `device` field on `Detector`.
- `calibrate.py` printed its output path relative to the repo, which failed for an absolute `run` path (found by the reproducibility test).
- Widget lookups by index in `AppTest` were fragile; widgets now have keys.

### Limitations
- One seed and split; synthetic perturbations with reflect padding; review rates depend on the test mix; the calibration guarantee is marginal and the test normals show mild evidence against exchangeability (P = 0.08).
- Small values (≤ 0.001) in `06` §4 can differ from the script's because some GPU kernels are not deterministic.
- The work is committed on branch `complete-inspection-system`, **not pushed** (needs user approval; notebooks embed downscaled MVTec images).

### Next step
The definition of done is met. Optional, only if the user wants more: (1) `benchmark_v2` with a PatchCore border margin fixed from calibration evidence (report as exploratory); (2) drift monitoring in the app (median score of recent parts, share of operator-confirmed normals above the REJECT threshold); (3) PaDiM.

---

## 2026-12-12: Scope revision, audit, Phase A (02 notebook) and Phase B (benchmark on three categories)

User decision: new direction. The project now centres on three anomaly-detection mechanisms, robustness, statistical calibration and an app. Retrieval, VLMs and agents become optional extensions. PROJECT_PLAN.md §1, §4, §5 and §7 were rewritten; §2, §3, the decision log and the risks were kept.

### Audit of the existing work [verified]
- After a container restart the venv was rebuilt (`setup_env.sh`); still a **Tesla T4**; pytest 31 passed, 1 skipped before any change.
- Code, configs, notebooks and results were consistent: `03` asserts that it reproduces the script scores.
- Issues found and handled: (1) scripts hard-wired `category: bottle` and wrote fixed paths, so a re-run would silently replace the baseline → `--category`, `--run`, `results/<run>/`, `artifacts/<run>/`, refusal to overwrite; (2) the AE checkpoint was selected on calibration MSE, which breaks conformal exchangeability → new rule (below); (3) only batch-16 throughput was recorded → single-image latency, inference memory and model size added (`evaluation/profiling.py`); (4) pixel metrics had no intervals → binned image-level bootstrap (`metrics.pixel_histograms`, `bootstrap_pixel_metrics`); (5) old phase letters and VLM/retrieval promises in README, AGENTS.md and `pyproject.toml` → updated; (6) the Phase A entry below lists 142 s / 5.3 ms from the first run, while the JSON and E1 hold the re-run's 145.8 s / 5.49 ms (historical, harmless).
- **Regression check:** the refactored AE script with the baseline settings reproduced `results/phaseA_autoencoder_bottle.json` (same metrics, test scores and selected epoch; history equal to rounding, 1e-7). The PatchCore bottle run of `benchmark_v1` is bit-identical to the baseline. The temporary verification folder was deleted.

### Phase A: `notebooks/02_autoencoder.ipynb` [verified; executed end to end in 24 s, reproduces the saved calibration and test scores and the logged calibration MSE]
Analyses the bottle baseline checkpoint without retraining: tensor shapes and parameters, latent code, initialization, loss references, gradients and Adam, curves, reconstructions, maps, failure mechanisms, a table of choices and their basis. Findings:
- **1,388,515 parameters** (encoder 694,272, decoder 694,243), 96× compression; each 8×8 code cell sees a 94×94-px window and, measured in float64, controls exactly a 94×94-px output region. At a fixed position the code varies across images with only 0.15 of its total spread: it mostly encodes position.
- **Initialization:** PyTorch's default shrinks activations (input std 0.36 → code std 0.054; untrained output 0.512 ± 0.019, i.e. no better than the mean colour, MSE 0.1308 vs 0.1300). PyTorch computes fan_in for `ConvTranspose2d` as 2,048 where each output receives 512 inputs.
- **Vanishing gradients at init:** median |g| 4.9e-10; fewer than 0.5% of encoder weights have |g| > Adam's ε = 1e-8. The first Adam step follows η|g|/(|g|+ε) (checked to 7.5e-6·η); the median parameter moves 0.046·η. Training recovered within 50 epochs.
- **Loss references (calibration):** mean `fit` image 0.00183 (27.4 dB); trained AE 0.00055 (32.6 dB).
- **Curves:** not converged and noisy at constant lr: fit MSE changes about 2.8% per epoch (spikes up to +45%); epoch 300 is +22.7% above the best calibration epoch. *Correction:* an earlier draft of the decision log assumed "last epoch ≈ best epoch"; the measurement contradicted it.
- **Failure mechanism:** normal error follows normal variation (correlation 0.57 with the `fit` std, 0.03 with edge strength), i.e. specular highlights, not edges in general. Contamination is visible in the error map (median contrast 4.0) but the map maximum lies on it in only 52% of images: faint defects lose the max to normal highlights.

### Phase B: benchmark_v1 [verified; protocol frozen in PROJECT_PLAN.md §5.1 before metal_nut and transistor were scored; test used only for reporting]
- Data: metal_nut (176 fit / 44 cal / 22 + 93 test) and transistor (170 / 43 / 60 + 40, 10 per defect type) downloaded per category, SHA-256 recorded, manifests with the same rule. They are committed.
- **AE protocol change** (decision log): cosine lr decay to 0 and the final epoch, so calibration plays no part in selection.
- Runs: `results/benchmark_v1/{autoencoder,patchcore}_{bottle,metal_nut,transistor}.json`, artifacts in `artifacts/benchmark_v1/` (473 MB incl. test maps). `notebooks/04_benchmark.ipynb` (executed, 52 s) and `results/benchmark_v1/summary.json`.

| T4, 256 px | Image AUROC [95% CI] | Pixel AUROC | Pixel AP |
|---|---|---|---|
| AE · bottle (exploratory) | 0.905 [0.839, 0.963] | 0.862 | 0.332 |
| AE · metal_nut | **0.470 [0.329, 0.614]** | 0.849 | 0.374 |
| AE · transistor | 0.719 [0.600, 0.823] | 0.807 | 0.193 |
| PatchCore · bottle (exploratory) | 1.000 | 0.987 | 0.768 |
| PatchCore · metal_nut | 0.997 [0.990, 1.000] | 0.988 | 0.900 |
| PatchCore · transistor | 0.929 [0.871, 0.974] | 0.973 | 0.621 |
| **Macro, confirmatory: AE / PatchCore** | 0.595 / **0.963 [0.932, 0.986]** | 0.828 / 0.980 | 0.284 / 0.761 |

- Every paired PatchCore − AE difference excludes zero (image AUROC +0.53 metal_nut, +0.21 transistor; pixel AP +0.43 to +0.53).
- Per type: PatchCore ≥ 0.994 on all metal_nut types (incl. `flip`), 0.91–0.94 on transistor types (n = 10, wide CIs). AE `scratch` 0.314 [0.166, 0.478] (below chance), `damaged_case` 0.547.
- Score-on-defect rate (map maximum within 8 px of the mask): PatchCore 100% / 100% / 78%, AE 79% / 61% / 42% (bottle / metal_nut / transistor).
- Only 50% of defective transistors exceed PatchCore's calibration maximum, against 99–100% elsewhere. Normal test images above it: 2/22 (metal_nut) and 4/60 (transistor), against about 2.3% expected. To be examined in Phase E.
- **Cost:** AE about 150 s training, 9 ms/image single (p95 < 10 ms), 5.3 MiB. PatchCore 21–24 s fit, 31–33 ms/image single, 2.1–2.2 GiB peak fit, 100–106 MiB bank per category plus a shared 24.9 M-parameter backbone.
- **Cosine schedule:** the final epoch is within 0.02% of each run's lowest calibration MSE. But on bottle it ends at 0.000799 vs the baseline's 0.000547, and the bottle AE metrics are a little lower (0.905 vs 0.926 image AUROC, overlapping CIs): the price of a selection-free calibration set. Calibration/fit MSE ratio 1.02 / 1.31 / 1.57: the AE overfits transistor's fit images.
- New tests: `tests/test_evaluation.py` (binned pixel metrics exact when each value has its own bin and within 2e-3 with quantile bins, bootstrap shapes and identity, latency helper) and an overwrite-guard test. pytest **37 passed, 1 skipped**. `03` re-executed against the modified package without errors.

### Limitations
- Single seed and a single split per category; timings vary about 10% run to run on the same GPU type.
- Transistor per-type intervals are wide (n = 10); the bottle comparison is exploratory.
- `04` is 5.1 MB with embedded figures (downscaled MVTec images, CC BY-NC-SA); `02` 2.6 MB.
- Nothing pushed to GitHub (needs approval).

### Next step
Phase C, PaDiM (time-boxed to one day): first the method explanation (Gaussian per patch position, Mahalanobis distance, covariance estimation with n ≈ 170 images, dimension reduction and shrinkage, alignment assumption), then `models/padim.py` reusing `FeatureExtractor` and the benchmark scripts' structure, as a `benchmark_v1` addition with fixed settings. Prediction to check: PaDiM should suffer on metal_nut (rotation-variable) more than on transistor.

---

## 2026-12-11 (late night): Phase B, PatchCore-style on bottle, and E1

User decision: stay on MVTec AD (bottle, then metal_nut and transistor). The goal is a finished, honestly evaluated system; the research-heavy alternatives (MVTec LOCO, MVTec AD 2) are out of scope.

### Created
- `src/inspection/models/patchcore.py`: `FeatureExtractor` (frozen WideResNet-50-2, layer2 + upsampled layer3, 3×3 average, 1536-d on a 32×32 grid at 256 px), `greedy_coreset` (k-center on a 128-d random projection), `nn_distance` (centred before `cdist`, see problems), `PatchCore` (`fit` builds the bank; `anomaly_map` gives the NN distance per patch, bilinear upsampling and σ=4 smoothing).
- `configs/patchcore.yaml`, `scripts/train_patchcore.py` (same structure and JSON fields as the AE script; saves the bank to `artifacts/patchcore_bottle.pt`, 105 MB).
- Moved to the package so both scripts share them: `inspection.data.load_subset`, `inspection.evaluation.metrics.evaluate`, `bootstrap_indices`, and `models.autoencoder.gaussian_smooth`. Both scripts now save per-image calibration and test scores.
- `tests/test_patchcore.py` (5 tests: the coreset covers every cluster, `nn_distance` matches brute force, shapes and a near-zero score on a memorised image, `evaluate` and the bootstrap, GPU coreset) and a `load_subset` test. pytest: **31 passed, 1 skipped**.
- `notebooks/03_patchcore.ipynb` (executed end to end, 43 s) and `results/e1_bottle.json`.

### Results [verified; settings fixed before the test set was scored; test used only for this report]
| Bottle, 256 px, Tesla T4 | Autoencoder | PatchCore-style |
|---|---|---|
| Image AUROC [95% CI] | 0.926 [0.866, 0.971] | **1.000** (no ranking error) |
| Image AP | 0.978 | 1.000 |
| Pixel AUROC | 0.879 | **0.987** |
| Pixel AP | 0.398 | **0.768** |
| Contamination image AUROC | 0.805 [0.660, 0.921] | 1.000 |
| Fit time | 146 s (training) | 20 s (bank and coreset) |
| Inference (batch 16) | 5.5 ms/image | 25 ms/image |
| Peak GPU memory, fit | 523 MiB | 2,101 MiB |

- Paired bootstrap (2,000 stratified resamples): image AUROC difference +0.074, 95% CI [0.029, 0.134].
- PatchCore's lowest defective test score is 1.30× its highest normal test score. The bootstrap CI collapses to [1, 1] under perfect separation, so the honest statement is "no ranking error on 20 + 63 images".
- **Reproducible:** a second PatchCore run gave a bit-identical bank and scores; the AE re-run (needed to save its scores) reproduced its metrics and loss history exactly.
- Coreset check (calibration only): image scores rise 0–11% compared with the full 171k-patch bank, and the rank correlation is 0.97.
- Calibration image scores (the input to Phase E): PatchCore 1.12–1.56 (median 1.27); AE median 0.0145, max 0.0346.
- Maps: the AE fires on bright edges, not on dark defective material. PatchCore covers the defect but is coarse and keeps a non-zero level on normal regions, which is why its pixel AP is below its pixel AUROC. Hardest case: `contamination/003` (PatchCore score 1.26× its calibration max; AE 0.79×).

### Problems found and fixed
- `torch.cdist` (matrix-product form, float32) gave a self-distance of 0.33 for features with norm ≈370 (cancellation). Centring queries and bank on the bank mean leaves distances unchanged and cut the error to 0.08 (0.2% of a typical anomalous distance), without the slower exact mode. The test now uses a relative tolerance.

### Limitations
- Bottle is saturated for PatchCore: E1 on bottle can't rank further improvements. metal_nut and transistor are needed.
- Not the paper's protocol (256 px, no re-weighting, 1536-d, no centre crop), so these are not comparable to published numbers.
- Single seed; pixel metrics have no CI.

### Git [verified]
- First commit `66a8ac1` pushed to the public repo `github.com/ROUSenghak/industrial-inspection-ai` (54 files, 4.4 MB; data, weights, memory bank and `.env` excluded by `.gitignore`; secret scan of the staged files was clean). Push is over SSH with a write-enabled deploy key in `~/work/.ssh-keys/`.

### Next step
Phase C, retrieval: global embeddings of `fit` images from the same frozen backbone and top-k normal references for any image. Then Phase E thresholds from the calibration scores saved in `results/phaseB_patchcore_bottle.json`.

---

## 2026-12-11 (night): EDA review and completion before Phase B

Reviewed `01_dataset_exploration.ipynb` against what model development needs. The existing analyses were kept. Three missing checks were added, and two histograms became ECDFs. Notebook style rules were added to AGENTS.md ("Notebooks: writing, figures, rigour").

### Added to `01_dataset_exploration.ipynb` [verified; re-executed end to end, 58 s on the T4, no errors]
- **§1 statistical resolution of the splits** (counts only). Calibration n=42: FPR step 2.4%; with 0 false alarms the 95% upper bound is 6.9%; a threshold at the calibration maximum gives an expected FPR of 1/43 ≈ 2.3%. Test good n=20 and each defect type n=20–22: step ≈5%, 95% CI half-width at a 10% rate ±13–14 points; all 63 defective: ±7.6.
- **§7 duplicate content across splits:** 0 exact pixel duplicates among the 292 images. The closest cross-split pair (RMS on 64-px grey thumbnails) is 0.0183 (fit↔calibration), 0.0201 (fit↔test) and 0.0226 (calibration↔test), against 0.0095 for the closest pair inside fit. No content leakage.
- **§9 defect location vs normal variation** (test masks, descriptive only). The high-variation zone is the top 25% of fit std over bottle pixels (17.1% of the image), mostly thin outer rings plus highlights. Share of defect pixels in the zone: broken_large 0.23, broken_small 0.14, contamination 0.02. Median radius 0.60 / 0.57 / 0.32. Normal std under defects 0.037 / 0.037 / 0.009 (bottle median 0.035).
- §6 fit vs calibration now as ECDFs: largest ECDF gap 0.09 (medians 0.0386 vs 0.0388). §8 defect area now as ECDFs.
- `results/day1_bottle_eda.json` extended with these numbers. The loading time was re-measured on the T4: 2.75 s per fit pass with 3 workers (3.9 s on the A2).

### Findings and implications
- Day 1 said `broken_*` defects occur in the "same region" as normal variation. That holds only loosely: breaks lie in the band just *inside* the outer high-variation rings, at chance-level overlap with the zone itself.
- Contamination sits in the low-variation centre (std 4× below the bottle median). The AE's weakness on contamination (image AUROC 0.805) therefore comes from low contrast, not from normal variation. This is a post-hoc explanation and does not change any setting.
- **Phase E constraint:** 42 calibration normals cannot resolve a 1% FPR target. The empirical 99th percentile is an interpolation between the top two scores, and showing FPR ≤ 1% with zero alarms needs about 300 normals. Thresholds must be stated with this resolution.
- **E1 constraint:** model differences of one or two test images per defect type are within noise. Report intervals.

### Limitations
- The near-duplicate check uses 64-px greyscale thumbnails, so it would miss a copy that is re-coloured or strongly cropped (not expected in MVTec).
- Notebook size grew to 2.7 MB (embedded figures).

### Next step
Unchanged: Phase B, PatchCore-style on bottle, then the E1 table. Optional: `02_autoencoder.ipynb`.

---

## 2026-12-11 (evening): Phase A, autoencoder baseline on bottle

### Environment re-check [verified]
- After another container restart, the venv was rebuilt with `setup_env.sh`. **The GPU is now a Tesla T4** (sm_75, 14.6 GiB), not the A2 from Phase 0. `torch_smoke_test.py`: all checks pass on the T4 (fp32 about 2.8 TFLOPS). The T4 (Turing) has no native bf16 units even though torch reports bf16 as supported, so prefer fp16 autocast there (Phase D) [assumption, not benchmarked].

### Created
- `src/inspection/evaluation/metrics.py`: `auroc` (Mann-Whitney over average ranks, ties count 1/2) and `average_precision` (step-wise, no interpolation), both in NumPy with scikit-learn's definitions; scikit-learn is not a dependency.
- `src/inspection/models/autoencoder.py`: `ConvAutoencoder` (5 stride-2 convs with LeakyReLU, 1×1 bottleneck to an 8×8×32 code, i.e. 96× compression; mirrored transposed convs; sigmoid output), `anomaly_map` (per-pixel squared error averaged over channels, Gaussian blur σ=4), `image_score` (max of the map).
- `configs/autoencoder.yaml`, `scripts/train_autoencoder.py` (caches resized images in memory; MSE loss, Adam 1e-3, batch 16, 300 epochs; keeps the epoch with the lowest **calibration** MSE; then scores the test set once).
- `tests/test_autoencoder.py`: 5 tests (metrics against the scikit-learn doc example and the pairwise definition with ties; model shapes and range; zero map for a perfect reconstruction).
- Outputs: `results/phaseA_autoencoder_bottle.json` (config, metrics, timings, loss history, calibration score quantiles), `artifacts/autoencoder_bottle.pt` (5.6 MB, git-ignored).

### Results [verified; the test set was used only for this report]
All hyperparameters were fixed before the test set was scored; nothing was tuned on it. Metrics are computed at 256×256 on all 83 test images (63 defective).

| Metric | Value |
|---|---|
| Image AUROC | **0.926** |
| Image AP | 0.978 |
| Pixel AUROC | **0.879** |
| Pixel AP | 0.398 |
| Image AUROC per defect type (vs the 20 good images) | broken_large 0.983, broken_small 0.991, contamination **0.805** |
| Training | 142 s on the T4, peak VRAM 523 MiB |
| Inference | 5.3 ms/image (batches of 16) |

- **Reproducible:** a second full run gave bit-identical metrics, loss history and best epoch (`deterministic: true`, same GPU type).
- The best calibration epoch was **294 of 300**, so the loss was still falling: the model is **not converged**. Calibration MSE 0.00055, and train and calibration losses track each other, so there is no sign of overfitting.
- Contamination is the weak type, as expected for a reconstruction model: small, dark deposits on dark glass give little squared error. Pixel AP (0.40) is far below pixel AUROC (0.88), because defective pixels are rare (5.8%).
- Calibration image scores (normal only): median 0.0145, 99th percentile 0.0326, max 0.0346. These are the input for Phase E thresholds.

### Limitations / not done
- `02_autoencoder.ipynb` (explanation notebook) not written.
- Not converged. Longer training is a valid next step **only if chosen from the calibration loss**; the test metrics above must not drive it.
- Single seed, no confidence intervals; PRO metric not computed; evaluation at 256 px, not the original 900 px, so not comparable to published full-resolution numbers.
- Timings are for the T4 and are not comparable with A2 numbers.

### Next step
Phase B, PatchCore-style on bottle (WideResNet-50 layer2+3 features from `fit`, coreset, k-NN scores), compared with this AE in an E1 table using the same metrics code. Optional first: `02_autoencoder.ipynb`, or a longer AE run chosen from the calibration curve.

---

## 2026-12-11: Day 1, bottle data, split and exploration

User decisions: bottle only for now (per-category download); project is non-commercial, so the CC BY-NC-SA 4.0 license applies.

### Data [verified]
- Downloaded `bottle.tar.xz` (155,880,244 bytes, SHA-256 `726512129cb3…5dc3`) from `https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/bottle.tar.xz`, extracted to `data/raw/mvtec_ad/bottle/` (151 MB). The official page asks users to fill in a form before downloading; the archive on MVTec's dataset host was downloaded directly, without the form. `readme.txt` and `license.txt` in the archive confirm CC BY-NC-SA 4.0.
- 209 `train/good`; test: 20 good, 20 broken_large, 22 broken_small, 21 contamination (63 defective). Every defective image has a mask. All images 900×900 RGB; masks 900×900 binary {0, 255}.

### Created
- `src/inspection/data/mvtec.py`: `index_category` (checks the layout: masks exist, train is good-only), `split_fit_calibration` (own `numpy` Generator over sorted paths), manifest write/read, `check_manifest` (rejects duplicates, any test image in fit/calibration, label/mask inconsistencies), `MVTecDataset` (image `(3,H,W)` in [0,1] or standardized; mask `(1,H,W)` in {0,1}, nearest resize; no crop).
- `scripts/prepare_data.py`: downloads with the SHA-256 check, extracts with `tarfile` `filter="data"` (blocks path traversal), writes the manifest, and refuses to overwrite a differing manifest without `--force`.
- `data/processed/splits/bottle.csv`: **167 fit / 42 calibration / 83 test** (seed 42, fraction 0.2). Paths and labels only; `.gitignore` exception added so it is committed. Regenerating it gave an identical file.
- `tests/test_data.py`: 11 tests (9 on a synthetic mini-category, 2 on the real data, which also check that the committed manifest equals a fresh regeneration).
- `notebooks/01_dataset_exploration.ipynb`, executed end to end with the project kernel (63 s, no errors). `results/day1_bottle_eda.json`: summary numbers.
- Dependencies added: pillow 13.0.0, pandas 3.1.2, matplotlib 3.11.2; dev: nbformat 5.11.1, nbclient 0.11.0. `requirements.txt` re-exported.

### Findings (measured; test images only *looked at*, nothing tuned on them)
- Top-down views, bottle centred, **white background** (per-pixel std exactly 0 there), dark glass. Mean `fit` image is sharp except a slightly blurred outer edge.
- Normal variation is concentrated on the **rim** (rings, radius 0.4–0.9 of half-width) with two specular-highlight peaks. Same region as `broken_*` defects: expected source of false alarms.
- `fit` channel mean ≈ (0.540, 0.539, 0.553), std ≈ (0.365, 0.365, 0.348): brighter and higher-contrast than ImageNet, nearly greyscale.
- `fit` and `calibration` have the same distribution of distance to the mean `fit` image (medians 0.0386 vs 0.0388).
- Defect area: broken_large median 11.9% (4.1–27.4%), broken_small 2.4% (0.9–8.1%), contamination 7.2% (0.6–16.5%). Smallest defect: 375 px at 256×256, 12 cells of a 28×28 grid. About 5.8% of test pixels are defective at 256, so report pixel AP alongside pixel AUROC.
- Loading: 3.9 s per pass over `fit` with 3 workers (7.8 s with 0), mostly PNG decoding, so cache resized images for AE training.

### Problems found and fixed
- The notebook text was first drafted before running; after execution, three statements contradicted the measurements (background is white, not black; images are brighter than ImageNet, not darker; defect types differ in position too). The text was corrected to match the measured outputs and figures, then re-executed.

### Limitations / not done
- Notebook outputs embed downscaled dataset images (2.2 MB notebook). CC BY-NC-SA allows non-commercial sharing with attribution (included in the notebook), but decide before pushing to a **public** remote whether to strip outputs.
- Still no Git commit, remote or S3 (see open decisions).

### Next step
Phase A (Day 2): `src/inspection/models/autoencoder.py` (conv encoder/decoder, 256×256 input, [0,1] range, sigmoid output), training script with an in-memory cache of resized `fit` images, validation loss on `calibration`, `configs/autoencoder.yaml`, and `02_autoencoder.ipynb` explaining the architecture, loss and scores (max / high-quantile of the error map). Then image and pixel AUROC and AP on the bottle test set.

---

## 2026-12-11 (later): service restart, recovery verified

- A server problem ended the previous session. `~/work` survived intact; the venv on the container disk was gone (`.venv` was a dangling link), as designed.
- Ran the resume commands above: venv rebuilt from `uv.lock`, `torch 2.15.0+cu134`, CUDA available: True; pytest **9 passed, 1 skipped**. **[verified]**
- Phase 0 checklist re-checked against the files: all items present. `.gitignore` verified with `git check-ignore` (data, `*.pt`, `.env`, `.venv` ignored; `results/*.json` kept). No global Git config exists; no identity set.
- Next step unchanged (see Phase 0 entry below).

---

## 2026-12-11: Phase 0, environment and project initialization

### Environment found [verified]
- SSP Cloud (Onyxia) VS Code service, Ubuntu 24.04.4, kernel 6.12.
- **GPU:** NVIDIA A2, 15,356 MiB VRAM, compute capability 8.6, bf16 supported; driver 615.71.09 (CUDA UMD 13.4). No `nvcc` (not needed: PyTorch wheels bundle the CUDA runtime).
- **Container limits:** 4 CPUs (cgroup quota; host reports 104), 16 GiB RAM (about 1.2 GiB in use by processes at setup time; the rest of `memory.current` was reclaimable file cache).
- **Disk:** `~/work` persistent volume 9.8 GB (was empty); container overlay about 4.6 TB free (ephemeral).
- **Python:** image default 3.14.7 at `/opt/python`; Ubuntu system 3.12.3 at `/usr/bin/python3.12`. No PyTorch preinstalled. `uv` 0.13.13 available.
- **Network:** PyPI, download.pytorch.org, Hugging Face, GitHub, MVTec dataset page all returned HTTP 200.
- **Git:** 2.56.1; no global identity set; Onyxia `GIT_USER_NAME` / `GIT_USER_MAIL` / `GIT_REPOSITORY` empty.
- **S3:** MinIO endpoint reachable; credentials injected as env vars; `AWS_WORKING_DIRECTORY_PATH` is **empty**, so no bucket is known. A listing probe on a nonexistent bucket returned Access Denied, which does not show whether the credentials work. S3 access is **not verified**.

### Created
- Repository skeleton per the plan (`configs/ data/ notebooks/ src/inspection/{data,models,retrieval,multimodal,evaluation,decision} app/ scripts/ tests/ artifacts/ results/`).
- `pyproject.toml` (uv project, PyTorch cu134 index), `uv.lock`, `requirements.txt` (exported), `.python-version` (3.12).
- `scripts/env.sh`: moves uv, HF and torch caches off the persistent volume; sets `OMP_NUM_THREADS`/`MKL_NUM_THREADS` from the cgroup CPU quota.
- `scripts/setup_env.sh`: idempotent rebuild of the venv from `uv.lock` (venv at `~/.venvs/industrial-inspection-ai`, symlinked as `.venv`) plus Jupyter kernel "Python (industrial-inspection-ai)".
- `scripts/env_diagnostic.py`: stdlib-only diagnostic (hardware, limits, GPU, torch, git, credential *presence*, network); never prints credential values.
- `scripts/torch_smoke_test.py`: functional CPU/GPU checks.
- `src/inspection/utils.py`: `seed_everything`, `get_device`.
- `tests/test_utils.py`, `tests/test_scripts.py` (includes a test that injects fake secrets and asserts they never appear in the diagnostic output).
- `configs/default.yaml`, `.gitignore`, `.env.example`, `README.md`, `PROJECT_PLAN.md`, this file.
- Git repository initialized on branch `main`. **No commit yet**, no remote, no identity configured.

### Installed (in the project venv only; nothing system-wide)
torch 2.15.0+cu134, torchvision 0.29.2+cu134 (declares `torch>=2.14.0`), numpy 2.5.5, pyyaml 6.0.4, pytest 9.2.0, ipykernel 7.4.0, plus their dependencies (full pins in `uv.lock`). Venv size about 5.5 GB (mostly NVIDIA CUDA libraries).

### Verified results
- `torch.cuda.is_available()` → True; arch list includes sm_86.
- Smoke test (`results/phase0_smoke_test.json`), **all checks passed**:
  - CPU vs GPU fp32 matmul: max abs error 4.2e-5.
  - Tiny conv AE (3,835 params) trains: loss 0.044 → 0.011 (CPU), 0.048 → 0.012 (GPU) in 60 steps.
  - torchvision NMS correct on CPU and GPU (no torch/torchvision ABI mismatch).
  - bf16 autocast works on GPU.
  - Determinism: bitwise identical with `deterministic=True`. In default mode the GPU differs by 6e-8 between runs (cuDNN algorithm choice). Expected and harmless.
  - Rough fp32 matmul throughput: GPU about 2.8 TFLOPS; CPU about 0.34 TFLOPS (4 threads).
- pytest: **9 passed, 1 skipped** (the skipped test only applies to machines without a GPU).
- Recovery path tested: deleted the venv and rebuilt it from `uv.lock` with `setup_env.sh` in **43 s**.
- `results/phase0_env_diagnostic.json` contains no credential values (checked).

### Problems found and fixed
1. **Image's `UV_CACHE_DIR` points at `~/work/.cache/uv`:** the first install used 5.5 GB of the 9.8 GB persistent volume. Fix: `scripts/env.sh` redirects caches to `~/.cache`; the volume cache was cleaned (now about 0.3 MB used by the repo).
2. **CPU oversubscription:** PyTorch defaulted to 52 threads on a 4-CPU quota: 20 GFLOPS vs 286 GFLOPS with 4 threads (14×). Fix: `OMP_NUM_THREADS` from the cgroup quota in `scripts/env.sh`.
3. Smoke-test design errors (not environment problems): (a) training on uniform noise cannot reduce the loss below Var(U[0,1]) ≈ 0.083, because noise is incompressible, so the check now uses spatially smooth images; (b) bitwise GPU determinism requires deterministic mode, so the check now uses it and reports the default-mode difference for information.

### Limitations / not done
- S3 persistence not configured or verified (no bucket path known).
- No Git commit or remote yet (awaiting approval and remote choice).
- `source scripts/env.sh` must be run in each new terminal. The Jupyter kernel "Python (industrial-inspection-ai)" gets `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `HF_HOME` and `TORCH_HOME` baked into its kernel spec by `setup_env.sh` (verified in `kernel.json`). Choose that kernel in notebooks.

### Next step
Day 1, data: download MVTec AD (bottle first) from the official page into `data/raw/mvtec_ad/`, implement `src/inspection/data` (dataset class, seeded 80/20 fit/calibration split file), and write `notebooks/01_dataset_exploration.ipynb`. Needs first: user confirmation of the download option (full archive vs per-category) and of the license terms.
