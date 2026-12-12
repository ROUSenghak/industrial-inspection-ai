# MEMORY.md

Short snapshot for resuming work. Keep it current and concise: replace stale lines rather than appending. Full history is in [PROGRESS.md](PROGRESS.md); scope and decisions are in [PROJECT_PLAN.md](PROJECT_PLAN.md).

_Last updated: 2026-12-12 (evening)_

## Current state

- **Project complete** against its definition of done: two detectors (AE from scratch, PatchCore-style) benchmarked on bottle / metal_nut / transistor (`benchmark_v1`), conformal decisions (`calibration_v1`), robustness (`robustness_v1`), Streamlit app, end-to-end latency (`latency_v1`), docs (`docs/technical_report.md`, `docs/interview_guide.md`). PaDiM skipped (optional).
- Key numbers: confirmatory macro image AUROC PatchCore **0.963 [0.932, 0.986]**, AE 0.595. `balanced` policy (α_reject 0.025 = above calibration max, α_review 0.10): PatchCore catches 100% / 100% / 90% of defects, false rejects 0/20, 2/22, 4/60. Fixed thresholds break under blur σ=2 / noise σ=0.05 (PatchCore fails safe, AE fails unsafe).
- Transistor's PatchCore normal scores peak in the 16 px image border (86% of calibration images); border exclusion **not adopted** (seen on test). Open decision 7 (a `benchmark_v2`).
- Notebooks: 01 data, 02 AE, 03 PatchCore, 04 benchmark, 05 calibration, 06 robustness (all executed end to end).
- App (UI refined 2026-12-12 evening): tabs Inspection / Performance / Methodology, helpers in `app/ui.py`, blind samples with ground-truth reveal, explicit verdict, warm-up at detector load (cold start ~0.43–0.45 s on T4 is CUDA init; warm PatchCore ~40–60 ms). Not yet viewed in a browser (light/dark).
- Last check: pytest **68 passed, 1 skipped**; GPU **Tesla T4**; `streamlit run app/streamlit_app.py` serves.
- Git: branch **`complete-inspection-system`** (phases E, D, F, docs, UI refinement) is **pushed** to origin (2026-12-12); not merged: `main` = `origin/main` at `ba7a49d`. Public repo `ROUSenghak/industrial-inspection-ai`; repo-local identity with the GitHub noreply email. Push and merge need user approval (notebooks embed downscaled MVTec images).

## Gotchas

- After every container restart the venv is gone (`.venv` dangling): `source scripts/env.sh && bash scripts/setup_env.sh`. The GPU type may change too.
- The Onyxia image points `UV_CACHE_DIR` at the persistent volume; `scripts/env.sh` overrides it.
- No scikit-learn or SciPy: metrics are NumPy; binomial / Beta / beta-binomial helpers use `math.lgamma` (`inspection.decision`).
- All scripts write `results/<run>/` and refuse to overwrite without `--overwrite`. A new protocol gets a new run name.
- Inference goes through `inspection.inference.load_detector` (artifacts + calibration scores of the same run). PatchCore p-values must use calibration scores from the *same* bank.
- Thresholds: use `decision.score_threshold` (conformal order statistic), never `np.quantile` (about 2× the false alarms at n ≈ 43).
- Small sets: about 43 calibration normals → min p ≈ 0.023; transistor has 10 test images per defect type. Don't read 1–2 image differences as evidence.
- metal_nut is not rotation-aligned; transistor is aligned (misalignment is anomalous to PatchCore).
- App tests use `AppTest` with widget keys (sidebar elements come after the main area in `at.button`, so use keys); `INSPECTION_APP_DATA` keeps test logs out of `app/data/`. No browser for screenshots in this container (Chromium lacks system libraries).
- Timings vary about 10% between runs on the same GPU; never compare across GPU types.
- Notebook style rules are in AGENTS.md. Interpretation text is written from executed outputs.

## Open decisions (need the user)

1. Merge branch `complete-inspection-system` into `main` (pushed, not merged).
2. S3 bucket/prefix (`AWS_WORKING_DIRECTORY_PATH` empty). Not blocking: artifacts regenerate deterministically.
3. Optional follow-ups: `benchmark_v2` with a border margin; drift monitoring in the app; PaDiM.
