# MEMORY.md

Short snapshot for resuming work. Keep it current and concise: replace stale lines rather than appending. Full history is in [PROGRESS.md](PROGRESS.md); scope and decisions are in [PROJECT_PLAN.md](PROJECT_PLAN.md).

_Last updated: 2026-12-11 (night)_

## Current state

- Done and verified: Phase 0 (environment), Day 1 (bottle data, split, EDA), Phase A autoencoder, **Phase B PatchCore-style on bottle + E1** (`03_patchcore.ipynb`, `results/e1_bottle.json`).
- Scope decided (user): stay on MVTec AD (bottle, then metal_nut and transistor); aim for a finished, honestly evaluated system, not research. LOCO and AD 2 are out.
- AE baseline (`scripts/train_autoencoder.py`, `configs/autoencoder.yaml`): image AUROC **0.926**, AP 0.978; pixel AUROC **0.879**, AP 0.398; contamination is weak (image AUROC 0.805). Bit-reproducible across two runs. Not converged (best calibration epoch 294/300). Details are in `results/phaseA_autoencoder_bottle.json`; the checkpoint is in `artifacts/autoencoder_bottle.pt` (lost if `~/work` is deleted; no S3 yet).
- PatchCore-style (main detector): image AUROC **1.000** (no ranking error), pixel AUROC **0.987**, AP 0.768; 20 s fit, 25 ms/image, bank `artifacts/patchcore_bottle.pt` (105 MB). Image AUROC gain over the AE +0.074, paired CI [0.029, 0.134]. Bit-reproducible.
- **Next:** Phase C retrieval (reuse the frozen WideResNet backbone on `fit`), then Phase E thresholds from `calibration_image_scores` in the results JSONs. Optional: `02_autoencoder.ipynb`.
- Data: `data/raw/mvtec_ad/bottle/`. Manifest `data/processed/splits/bottle.csv`: 167 fit / 42 calibration / 83 test (20 good, 63 defective).
- Last check: pytest **31 passed, 1 skipped**; GPU now a **Tesla T4** (was A2 in Phase 0).
- Git: **public** GitHub repo `ROUSenghak/industrial-inspection-ai`, first push 2026-12-11 (`main`, notebook outputs kept). Repo-local identity `ROU Senghak` with the GitHub noreply email (never the personal one). Remote `origin` = `git@github.com:ROUSenghak/industrial-inspection-ai.git` over SSH with a per-repo deploy key in `~/work/.ssh-keys/` (outside the repo, survives restarts; set via `core.sshCommand` in `.git/config`). Revoke it on GitHub under Settings → Deploy keys.

## Gotchas

- After every container restart the venv is gone (`.venv` dangling): `source scripts/env.sh && bash scripts/setup_env.sh`. The GPU type may change too.
- The Onyxia image points `UV_CACHE_DIR` at the persistent volume; `scripts/env.sh` overrides it. Without it, one install filled 5.5 of 9.8 GB.
- No scikit-learn or SciPy: metrics are NumPy (sklearn definitions) in `src/inspection/evaluation/metrics.py`.
- Bottle background is white (std 0). Normal variation is concentrated in thin outer rim rings and specular highlights.
- PNG decoding dominates loading: the AE script decodes each subset once into memory.
- Any AE change (e.g. more epochs) must be justified from the calibration loss, not the test metrics.
- PatchCore scores depend on the bank: thresholds must use calibration scores from the *same* coreset bank. `nn_distance` centres features because float32 `cdist` loses about 1e-3 of the feature norm.
- Small sets: 42 calibration normals give an FPR resolution of about 2.4%, so a 1% target is not measurable (about 300 normals needed). The test set gives ±13–14 points per defect type. Don't read differences of 1–2 test images as evidence.
- No duplicated content across splits (checked in `01` §7). Rim breaks lie just inside the high-variation rings, not on them; contamination is in the low-variation centre (a low-contrast problem).
- Notebook style rules are in AGENTS.md ("Notebooks: writing, figures, rigour"): ECDF/KDE over histograms, fixed colour per entity, text written from executed outputs.

## Open decisions (need the user)

1. S3 bucket/prefix for artifacts (`AWS_WORKING_DIRECTORY_PATH` is empty; S3 access not verified). Needed before Day 3 checkpoints.
2. Dev anomaly protocol: normal-only calibration (default) vs a dev/final-test split of the test set.
3. VLM: local open model vs API (paid usage needs explicit approval).
