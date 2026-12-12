# Technical report

What the system does, how it works, what was measured and what it cannot claim. Every number comes from a file under
`results/` produced by the scripts listed in §11; the notebooks show the analyses. Labels follow PROJECT_PLAN.md:
**measured** (from a run), **guarantee** (a theorem under stated assumptions), **assumption**, **hypothesis**.

## 1. Problem

Visual inspection of manufactured parts (MVTec AD: bottle, metal_nut, transistor). For each image the system must
**detect** whether the part is defective, **localize** the defect, and **decide**: PASS, HUMAN REVIEW or REJECT.

Constraints that shape every choice:
- **Only normal images for training** (unsupervised anomaly detection). Defects are rare and varied, and new defect types
  appear, so a classifier trained on known defects would miss unseen ones.
- **Small data:** 209–220 normal training images per category, 83–115 test images.
- **Decisions must state their error rates honestly**, with the uncertainty of small samples.

## 2. Data protocol

- `train/good` is split once (seed 42, 20%) into **fit** (167–176 images: AE training, PatchCore memory bank) and
  **calibration** (42–44 images: thresholds and p-values only). The split is a committed CSV manifest checked by
  `inspection.data.check_manifest` (no test image can enter fit or calibration).
- The official **test** split (normal + defective, with masks) is used **only for reporting**. No model, hyperparameter,
  threshold or policy was chosen from it. Every protocol (`benchmark_v1`, `calibration_v1`, `robustness_v1`) was fixed
  in a config before its test results were computed.
- Bottle's test results influenced the choice of PatchCore as the main detector, so bottle is *exploratory*; metal_nut and
  transistor are *confirmatory*.
- Preprocessing: resize to 256×256 (bilinear, antialias, no crop, so border defects are kept), masks nearest. The AE takes
  [0, 1] images; PatchCore standardizes with ImageNet statistics.

## 3. Detectors

| | Convolutional autoencoder (from scratch) | PatchCore-style (pretrained features) |
|---|---|---|
| Idea | learn to reconstruct normal images; defects reconstruct badly | store normal patch features; a defect patch is far from all of them |
| Architecture | 5 stride-2 convs (32-64-128-128-128, LeakyReLU) → 1×1 bottleneck to an 8×8×32 code (96× compression) → mirrored transposed convs, sigmoid | frozen WideResNet-50-2 (ImageNet), layer2 + layer3 features, 3×3 local average, layer3 upsampled → 1536-d vector per cell of a 32×32 grid |
| Learnable parameters | 1,388,515 (encoder 694,272, decoder 694,243), trained by Adam on pixel MSE | none trained. 24.9 M frozen backbone parameters; the "model" is the memory bank: 17.1–18.0 k patches × 1536 (10% greedy coreset of 171–180 k fit patches), 100–106 MiB |
| Hyperparameters | lr 1e-3 with cosine decay to 0, batch 16, 300 epochs, final epoch kept | layers, 3×3 averaging, coreset 10%, 128-d random projection for the coreset, all paper defaults |
| Fit | ~150 s on a T4 | 21–24 s (feature extraction + coreset) |
| Anomaly map | channel-mean squared error, Gaussian σ = 4 px | nearest-neighbour Euclidean distance per patch, upsampled, Gaussian σ = 4 px |
| Image score | max of the map (both models; so the comparison isolates the representation) | |

**Why PatchCore works where the AE fails:** pretrained features already encode texture and shape. Nearest-neighbour
matching then needs no training, and every rare normal patch stays in the bank (the coreset keeps the farthest points).
The AE must learn its representation from about 170 images. It reconstructs normal variation (highlights, textures)
imperfectly and some defects too well. On metal_nut, scratched nuts even score *lower* than normal ones (`04` §3).

"PatchCore-style" because it departs from the paper: 256 px input, no centre crop, 1536-d features without projection,
no neighbourhood re-weighting. Published numbers are therefore not claimed.

**Training checkpoint rule (AE).** The benchmark AE keeps the **final** epoch of a cosine-annealed run. Selecting the
epoch with the lowest calibration loss would make the calibration scores depend on the selection, which breaks the
exchangeability that conformal p-values need (§5). The bottle-baseline AE, which did select on calibration, is excluded
from calibration.

## 4. Inference workflow

`PIL image → preprocess (256², [0,1]) → detector.anomaly_map → image score = max → conformal p-value → policy → decision`,
implemented once in `inspection.inference` (`load_detector`, `inspect`) and shared by the app and the robustness study.
The detector is rebuilt from `artifacts/benchmark_v1/` (AE weights or PatchCore bank). Its calibration scores come from
the same run's results file, so p-values always refer to the same model and bank.

## 5. Calibration and decisions (`inspection.decision`, `05_calibration.ipynb`)

**Conformal p-value.** For a new score $s$ and calibration scores $c_1..c_n$ of held-out normal images:
$p(s) = \frac{1 + \#\{i: c_i \ge s\}}{n+1}$.

- **Guarantee:** if the new part is normal and its score is *exchangeable* with the calibration scores (same distribution,
  nothing selected on them), then $P(p \le \alpha) \le \alpha$. This holds marginally, averaged over calibration sets.
- $p \le \alpha$ is the same rule as $s >$ the $k$-th largest calibration score, $k = \lfloor \alpha (n+1) \rfloor$
  (`score_threshold`). So the p-value is a **rank**. It puts detectors on one scale. **It is not the probability that the
  part is defective**, and it says nothing about missed defects.
- **Policy** (`configs/decision.yaml`, fixed from the calibration sizes before any test decision): REJECT if
  $p \le \alpha_{reject}$, HUMAN REVIEW if $p \le \alpha_{review}$, else PASS. Default `balanced`: $\alpha_{reject} = 0.025$
  ($k = 1$, above every calibration normal), $\alpha_{review} = 0.10$ ($k = 4$). Alternatives: `cautious`
  ($\alpha_{review} = 0.20$) and `binary` (no review band).

**Finite-sample limits (measured / derived for n = 42–44):**
- The smallest possible p-value is $1/(n+1) \approx 0.023$, so a REJECT level below 2.3% can never fire.
- For one fixed calibration set, the false-alarm rate of the rule is random, $\text{Beta}(k, n+1-k)$. With 95%
  confidence over calibration draws, the false-REJECT rate is ≤ 6.6–6.9% ($k = 1$) and the not-PASS rate ≤ 16.7–17.4%
  ($k = 4$). Certifying ≤ 1% with $k = 1$ would need about 300 normals ($0.99^n \le 0.05$).
- The plain `np.quantile(cal, 1 − α)` interpolates inside the top of the sample: at α = 0.025 it delivers a 4.6% false-alarm
  rate instead of 2.3% (simulation, 20,000 calibration draws).
- Miss rates can only be measured on labelled defects (the test set), with exact Clopper-Pearson intervals.
- **Exchangeability check:** under exchangeability, the number of test normals above the $k$-th calibration score is
  beta-binomial. This gives an exact test (`exceedance_tail`).

## 6. Results

### E1: detection and localization (`benchmark_v1`, `04_benchmark.ipynb`), T4, 256 px, 95% bootstrap CIs

| | Image AUROC | Pixel AUROC | Pixel AP |
|---|---|---|---|
| AE · bottle (exploratory) | 0.905 [0.839, 0.963] | 0.862 | 0.332 |
| AE · metal_nut | 0.470 [0.329, 0.614] | 0.849 | 0.374 |
| AE · transistor | 0.719 [0.600, 0.823] | 0.807 | 0.193 |
| PatchCore · bottle (exploratory) | 1.000 | 0.987 | 0.768 |
| PatchCore · metal_nut | 0.997 [0.990, 1.000] | 0.988 | 0.900 |
| PatchCore · transistor | 0.929 [0.871, 0.974] | 0.973 | 0.621 |
| Macro, confirmatory: AE / PatchCore | 0.595 / **0.963 [0.932, 0.986]** | 0.828 / 0.980 | 0.284 / 0.761 |

Every paired PatchCore − AE difference excludes zero.

### E3: decisions (`calibration_v1`, `balanced` policy; test set, reporting only)

| | Normal: false REJECT | Normal: not PASS | Defective: caught (REVIEW or REJECT) | Defective: REJECT | Defective: missed | Review rate |
|---|---|---|---|---|---|---|
| PatchCore · bottle | 0/20 | 1/20 | 63/63 | 63/63 | 0/63 | 1% |
| PatchCore · metal_nut | 2/22 | 5/22 | 93/93 | 92/93 | 0/93 | 3% |
| PatchCore · transistor | 4/60 | 7/60 | 36/40 | 20/40 | 4/40 (10%, CI [3, 24]%) | 19% |
| AE · bottle / metal_nut / transistor | 0/20, 1/22, 1/60 | | | | 30%, 87%, 62% | |

- On transistor, the review band carries half of the detections. `binary` (no band) would miss 20/40, `cautious` 0/40
  at the cost of 27% of normals not passed.
- Test normals exceed the calibration maximum more often than exchangeability predicts. For PatchCore, pooled over the
  three categories: 6 observed vs 2.3 expected, P = 0.08 (weak evidence of a shift between `train/good` and `test/good`).

### E2: robustness (`robustness_v1`, `06_robustness.ipynb`; clean models and policy kept fixed)

- **Ranking vs decisions:** PatchCore's image AUROC changes by ≤ 0.012 under brightness/contrast ×0.8/×1.2 and blur
  σ = 1, but the fixed thresholds break. Blur σ = 2 or noise σ = 0.05 leaves 100% of normal parts not passed in every
  category, as do brightness or contrast ×0.8 on bottle (white background turned grey).
- **Failure direction:** PatchCore fails safe (never misses a defect on bottle or metal_nut in any of the 12
  conditions; at most 5/40 on transistor). The AE fails unsafe: blur lowers its scores and raises misses (bottle 30% →
  48%, transistor 62% → 88%) while it raises fewer alarms.
- **Transistor and the image border:** 86% of calibration normals (and 87% of test normals) have their map maximum in
  the 16 px border band, against 5–9% on the other categories. Scored on the interior only, transistor's clean AUROC
  would be 0.994 instead of 0.929. Misalignment remains a real weakness in the interior (AUROC 0.930 at 5°, 0.823 at
  8 px). Hypothesis: CNN features at the frame edge, where the board pattern is cut, vary more than anything inside.
  Not adopted, because it was found on test data (§10).

### E4: cost (T4 GPU; 4 CPU threads)

| | Fit | Stored model | Model latency, batch 1 (`benchmark_v1`) | End-to-end inspection p50, GPU / CPU (`latency_v1`) |
|---|---|---|---|---|
| AE | ~150 s training | 5.3 MiB | 9 ms | 31–68 ms / 40–80 ms |
| PatchCore | 21–24 s, no training | 100–106 MiB bank + 24.9 M-param backbone | 31–33 ms | 51–101 ms / 337–380 ms |

End to end = PNG decode at full resolution (20–49 ms, the largest share after the PatchCore model) + resize + model +
decision (< 0.2 ms). The first call after loading a detector is a cold start: on the T4, PatchCore's first call took
451 ms (model step 432 ms, CUDA / cuDNN kernel initialization) against 38–59 ms for the next calls. The app therefore
runs one warm-up inspection on a blank image when it loads a detector, shows warm latency per inspection, and reports
the cold-start time separately (434 ms in the app's own measurement).

## 7. Computational trade-offs

- PatchCore's model step is about 3.5× slower than the AE's on GPU (31–33 vs 9 ms) and about 20× slower on CPU (304–316
  vs 15–18 ms: backbone forward + nearest-neighbour search over about 17 k bank vectors); end to end on CPU the gap is
  5–8×. Its stored model is about 20× larger per category. It still inspects about 3 parts per second
  on 4 CPU cores, and needs no training.
- Memory: the bank grows linearly with fit images × patches. The 10% coreset cuts it from about 1 GB to about 100 MiB.
  The calibration-set check showed rank correlation 0.97 with the full bank (`03`).
- Recalibration after a station change needs only new normal images and seconds of compute (score them, store the
  scores), with no retraining.

## 8. Failure cases

- **Logical anomalies:** a misplaced or missing transistor (`misplaced`, 2/10 missed by PatchCore). Every local patch looks
  normal, and local matching has no notion of global layout.
- **Thin defects on transistor leads** (`bent_lead`, `cut_lead`): scores near the normal range, so half of the
  transistor defects end in review rather than REJECT.
- **Border-dominated normal scores** (transistor, §6 E2): normal variation at the frame edge sets the threshold, which
  hides faint defects.
- **AE:** low-contrast contamination on bottle (13/21 missed), every metal_nut type, and decisions made for the wrong
  reason (a REVIEW triggered by a spot off the defect, `06` §5).
- **Distribution shift:** global photometric changes move every normal score past fixed thresholds.

## 9. Limitations

- One seed and one fit/calibration split per category. Small test sets (transistor: 10 images per defect type), hence
  wide intervals.
- The calibration guarantee is marginal and assumes exchangeability; the test normals show mild evidence against it.
  Nothing bounds the miss rate except test-set measurement.
- Evaluation at 256 px, not the original 900–1024 px, so very small defects may be lost. No PRO metric.
- Robustness perturbations are synthetic (with reflect padding at the border), two levels each. No images from a real
  changed station.
- Test-set class mixes (18–81% defective) are not production prevalences, so overall review rates are illustrative.
- The app is a single-user demo: CSV logs, no authentication, no audit trail beyond append-only files.
- PaDiM, planned as a third detector, was not implemented (optional; first in the plan's cut order).

## 10. Future improvements (in order of expected value)

1. **Border margin for PatchCore** (`benchmark_v2`): exclude a margin from the image score, fixed from calibration
   evidence. Report as exploratory, or validate on new data, since the effect was seen on test.
2. **Drift monitoring and recalibration:** track the median score of incoming parts and the share of operator-confirmed
   normals above the REJECT threshold. Refresh the calibration set from recent normals when either drifts.
3. **Larger calibration sets** (≥ 300 normals) to certify low false-reject rates. Use a cost-based choice of the review
   band, checked on new labelled data.
4. **Logical anomalies:** a global component (e.g. comparison with aligned reference images, or MVTec LOCO-style
   methods) for missing or misplaced parts.
5. **Augmentation or photometric normalization** at fit time, if a station's variation is known in advance.

## 11. Reproduction

```bash
source scripts/env.sh && bash scripts/setup_env.sh          # environment (venv off the persistent volume)
for c in bottle metal_nut transistor; do .venv/bin/python scripts/prepare_data.py --category $c --download; done
for c in bottle metal_nut transistor; do                     # E1: benchmark_v1 (about 3 min per category on a T4)
  .venv/bin/python scripts/train_patchcore.py --category $c
  .venv/bin/python scripts/train_autoencoder.py --category $c
done
.venv/bin/python scripts/calibrate.py       # E3: results/calibration_v1/summary.json (seconds, no GPU)
.venv/bin/python scripts/robustness.py      # E2: results/robustness_v1/ (about 6 min on a T4)
.venv/bin/python scripts/latency.py         # E4: results/latency_v1.json
.venv/bin/python -m pytest -q               # 60 passed, 1 skipped on the GPU machine
.venv/bin/streamlit run app/streamlit_app.py
```
All scripts refuse to overwrite an existing result without `--overwrite`. Determinism: the AE trains bit-reproducibly
on the same GPU type; PatchCore re-fits give a bit-identical bank; `calibrate.py` reproduces its committed summary
exactly (tested); re-scoring the test set from the artifacts matches the saved scores within 1e-4 (checked by
`robustness.py` and the tests).
