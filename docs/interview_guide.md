# Interview guide

A short preparation sheet based on what this project actually implements and measured. Details and every number:
[technical_report.md](technical_report.md).

## The 60-second pitch

> I built an industrial visual inspection system on MVTec AD, for three product categories. Detectors are fitted on
> normal images only: a convolutional autoencoder trained from scratch, and a PatchCore-style nearest-neighbour detector
> on frozen ImageNet features. On the two categories I kept untouched during development, PatchCore reaches a macro
> image AUROC of 0.963 with a 95% CI of 0.93–0.99, against 0.595 for the autoencoder. Scores become PASS / HUMAN REVIEW /
> REJECT through split-conformal p-values calibrated on about 43 held-out normal images per category. I state what that
> sample size can and cannot guarantee. A robustness study shows that the ranking survives mild acquisition changes but
> the fixed thresholds do not, so recalibration and drift monitoring are part of the design. Everything is served in a
> Streamlit app with operator feedback, and covered by 68 tests.

## Questions to expect, with answers grounded in the project

**Why only normal images?** Defects are rare, varied and partly unknown in advance. A model of "normal" flags anything
unusual, including new defect types. The price: it also flags unusual normal parts, and it can't tell *which* defect.

**How does PatchCore work?** A frozen WideResNet-50 describes each 8×8-pixel cell (with context) by a 1536-d vector
(layer2 + layer3). The vectors of all normal fit images form a memory bank, reduced to 10% by greedy k-center selection,
which keeps the rare normal patches. A test patch's anomaly score is its distance to the nearest bank vector. The image
score is the maximum over the smoothed map. Nothing is trained.

**Why did the autoencoder fail?** It learns its own features from about 170 images. It reconstructs normal variation
(highlights, textures) imperfectly, and some defects too well. On metal_nut it is at chance (AUROC 0.47), and scratches
score *lower* than normal parts. Pixel AUROC (0.85) hides this; image-level decisions expose it.

**What is a conformal p-value? Is it the probability of a defect?** No. It is the rank of the part's score among the
held-out normal scores: (1 + number of calibration normals scoring at least as high) / (n + 1). If the part is normal and
exchangeable with the calibration images, P(p ≤ α) ≤ α. It says nothing about how likely a defect is, or about misses.

**Why can't you promise a 1% false-reject rate?** With n = 43 the smallest p-value is 1/44 ≈ 2.3%. Even "reject above every
calibration normal" has a realized false-reject rate that varies between calibration sets (Beta(1, n)). It is at most
6.7% with 95% confidence. A 1% bound needs about 300 normals.

**Why not just use the 99th percentile of normal scores?** With small n, `np.quantile` interpolates inside the top of the
sample and roughly doubles the false-alarm rate (simulated 4.6% instead of 2.3% at α = 0.025). The conformal order
statistic with the n + 1 correction gives exactly k/(n+1).

**Why the final epoch instead of early stopping on the calibration set?** Choosing the checkpoint by calibration loss
would make the calibration scores depend on the selection, breaking exchangeability. Cosine decay of the learning rate
makes the last iterate stable without using calibration data.

**How did you avoid test-set leakage?** A committed split manifest with automatic leakage checks. Every protocol was
frozen in a config before its test results existed. Bottle, whose results influenced the choice of detector, is
labelled exploratory. When I found something on the test set (the border effect), I documented it as a hypothesis for a
new protocol instead of adopting it.

**What happens when the camera or lighting changes?** PatchCore's ranking is almost unchanged under brightness, contrast
or slight blur, but every normal score rises. Blur σ = 2 px or moderate noise leaves no normal part passed. That failure
is safe: no defect slipped through on bottle or metal_nut in any condition. The autoencoder fails unsafe: blur lowers its
scores and it misses up to 88% of transistor defects while raising fewer alarms. So: recalibrate after station changes,
and monitor the score distribution, not just the reject rate.

**What was the most interesting finding?** On transistor, 86% of the *calibration* normals reach their maximum score in
the 16 px image border. Normal variation at the frame edge sets the threshold, which explains much of the weaker result
there (interior-only AUROC would be 0.994 vs 0.929). I did not adopt the fix, because I saw its effect on the test set.

**What are the failure cases?** Logical anomalies (a misplaced transistor: every patch looks normal), thin lead defects
that land in review, and global acquisition shifts. For the AE, decisions are sometimes right for the wrong reason (the
peak lies off the defect).

**What would you do next?** A border margin in a new protocol; drift monitoring with recalibration from
operator-confirmed normals; more calibration images; a global/logical component for missing or misplaced parts.

**Cost?** PatchCore: 21–24 s to build a bank, 100–106 MiB per category plus a shared 25 M-parameter backbone, 25–41 ms
model time on a T4, about 50–100 ms end to end including PNG decoding, about 0.35 s on 4 CPU cores. The AE: 150 s training,
5 MiB, 7 ms on GPU.

## Concepts to master

- **Anomaly detection vs classification**: one-class modelling, why AUROC is threshold-free, why AP matters when
  positives are rare (5.8% of bottle test pixels are defective).
- **Autoencoders**: bottleneck, reconstruction error as a score, why they can reconstruct anomalies too, transposed
  convolutions, initialization and Adam's ε effect on vanishing early gradients (`02`).
- **Transfer learning**: frozen ImageNet features, receptive field, why mid-level layers (2–3) suit local defects better
  than the last layer.
- **Nearest-neighbour methods**: memory bank, greedy k-center coreset, random projection (Johnson–Lindenstrauss), float32
  cancellation in `cdist` and why centring fixes it.
- **Evaluation statistics**: stratified and paired bootstrap, percentile CIs, Clopper–Pearson intervals, why 1–2 images
  of difference are noise at n = 10–20.
- **Conformal prediction**: exchangeability, marginal vs calibration-conditional guarantees, Beta distribution of order
  statistics, beta-binomial test of exchangeability.
- **Decision design**: three-way decisions, review band as a cost/risk trade-off, coverage vs error, base rates.
- **Distribution shift**: covariate shift, ranking vs calibration robustness, fail-safe vs fail-unsafe, monitoring.
- **Engineering**: reproducible runs (seeds, deterministic kernels, manifests, no-overwrite outputs), cached model
  loading, GPU synchronization for honest timing, tests at unit and integration level.

## Suggested résumé entry

**Industrial visual inspection system (MVTec AD), personal project**, Python, PyTorch, Streamlit
- Built unsupervised anomaly detection and localization on three product categories: a convolutional autoencoder trained
  from scratch and a PatchCore-style detector on frozen WideResNet-50 features. Reached macro image AUROC 0.963
  [95% CI 0.93–0.99] on held-out categories vs 0.595 for the autoencoder, with paired bootstrap comparisons.
- Designed a PASS / HUMAN REVIEW / REJECT decision layer from split-conformal p-values on held-out normal images, with
  finite-sample bounds, exact binomial intervals and an exchangeability test. On metal_nut and transistor it caught 100% and
  90% of defects while rejecting 2/22 and 4/60 normal parts.
- Stress-tested the system under 12 acquisition perturbations. Showed that ranking quality survives while fixed thresholds
  fail, and diagnosed a frame-border effect behind most transistor false alarms.
- Delivered a tested Streamlit inspection app (heatmaps, p-values, latency, operator feedback, history), with
  reproducible protocols, frozen configs and 60 automated tests.
