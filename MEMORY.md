# MEMORY.md

Short snapshot for resuming work. Keep it current and concise: replace stale lines rather than appending. Full history is in [PROGRESS.md](PROGRESS.md); scope and decisions are in [PROJECT_PLAN.md](PROJECT_PLAN.md).

_Last updated: 2026-12-12_

## Current state

- **Scope revised 2026-12-12 (user):** three detectors (AE from scratch, PatchCore-style, PaDiM time-boxed), benchmark on bottle / metal_nut / transistor, robustness, calibration with conformal p-values and PASS / REVIEW / REJECT, Streamlit app. Retrieval, VLM and agents are optional extensions. Budget about one week from 2026-12-12. Roadmap: PROJECT_PLAN.md §4.2.
- Done and verified: pre-revision bottle work; **Phase A** (`02_autoencoder.ipynb`); **Phase B** (`benchmark_v1`, `04_benchmark.ipynb`, `results/benchmark_v1/` with `summary.json`).
- `benchmark_v1` (protocol PROJECT_PLAN.md §5.1, frozen): bottle exploratory, metal_nut and transistor confirmatory. Confirmatory macro image AUROC: PatchCore **0.963 [0.932, 0.986]**, AE 0.595. PatchCore metal_nut 0.997, transistor 0.929 (image AP 0.85; only 50% of defectives above the calibration max). AE at chance on metal_nut (0.470).
- AE in `benchmark_v1`: cosine lr decay + final epoch (calibration not used for selection). The bottle baseline AE (`results/phaseA_*`, `artifacts/autoencoder_bottle.pt`) used constant lr + best calibration epoch. Both are kept.
- **Next:** Phase C PaDiM: explain the method first, then `models/padim.py`, add it to `benchmark_v1` with fixed settings. Then Phase E (recommended before D; open decision 6).
- Data: all three categories in `data/raw/mvtec_ad/`; manifests committed (bottle 167/42/83, metal_nut 176/44/115, transistor 170/43/100).
- Last check: pytest **37 passed, 1 skipped**; GPU **Tesla T4**.
- Git: public repo `ROUSenghak/industrial-inspection-ai`; last push 2026-12-11. **The 2026-12-12 work is not committed or pushed** (needs user approval). Repo-local identity `ROU Senghak` with the GitHub noreply email (never the personal one). Remote over SSH with a per-repo deploy key in `~/work/.ssh-keys/` (`core.sshCommand` in `.git/config`).

## Gotchas

- After every container restart the venv is gone (`.venv` dangling): `source scripts/env.sh && bash scripts/setup_env.sh`. The GPU type may change too.
- The Onyxia image points `UV_CACHE_DIR` at the persistent volume; `scripts/env.sh` overrides it.
- No scikit-learn or SciPy: metrics are NumPy (sklearn definitions). Pixel CIs use binned counts (`pixel_histograms`; binned AP can differ from exact by about 1e-3).
- Model scripts: `--category`, `--run`; outputs `results/<run>/`, `artifacts/<run>/` (including test maps); they refuse to overwrite without `--overwrite`. A new protocol gets a new run name.
- PatchCore scores depend on the bank: thresholds must use calibration scores from the *same* bank. `nn_distance` centres features (float32 `cdist` cancellation).
- Small sets: about 43 calibration normals per category give an FPR resolution of about 2.3%; transistor has 10 test images per defect type. Don't read 1–2 image differences as evidence.
- metal_nut is **not rotation-aligned** (normal std high over the whole nut); transistor is aligned except for the leads. This matters for PaDiM (per-position Gaussians).
- AE findings (`02`): default init plus Adam's ε slow early encoder learning; at constant lr the loss fluctuates about 3% per epoch; normal error follows normal variation (highlights), and faint defects lose the max.
- Timings vary about 10% between runs on the same GPU; never compare across GPU types.
- Notebook style rules are in AGENTS.md. Interpretation text is written from executed outputs.

## Open decisions (need the user)

1. S3 bucket/prefix (`AWS_WORKING_DIRECTORY_PATH` empty). Not blocking: artifacts regenerate deterministically.
2. Order of Phases D and E (E first recommended).
3. Approval to commit and push the 2026-12-12 work (notebooks embed downscaled MVTec images).
