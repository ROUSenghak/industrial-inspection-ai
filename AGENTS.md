# AGENTS.md

Instructions for AI coding agents working in this repository. Humans: start with [README.md](README.md).

## Where things are documented (read these, don't duplicate them)

| File | Holds |
|---|---|
| [PROJECT_PLAN.md](PROJECT_PLAN.md) | Scope, data protocol, phases, experiments (E1–E4), decision log, open decisions, risks. The reference. |
| [PROGRESS.md](PROGRESS.md) | Dated log, newest first: what was done, what was **verified by running it**, problems, exact next step. |
| [MEMORY.md](MEMORY.md) | Short snapshot for resuming: current state, gotchas, open questions. |
| [README.md](README.md) | Quickstart, layout, storage strategy, license. |

At the start of a session: read MEMORY.md, then the latest PROGRESS.md entry and its "Next step".

## Project in one paragraph

Industrial visual inspection on MVTec AD (bottle, metal_nut, transistor): anomaly detection fitted on normal images only with two mechanisms (CNN autoencoder trained from scratch, PatchCore-style nearest neighbour on pretrained features; PaDiM was skipped), pixel anomaly maps, a benchmark with intervals and cost (`benchmark_v1`), PASS / HUMAN REVIEW / REJECT from split-conformal p-values calibrated on held-out normals (`calibration_v1`), a robustness study under acquisition changes (`robustness_v1`), end-to-end latency (`latency_v1`) and a Streamlit app (`app/streamlit_app.py`). Full write-up: `docs/technical_report.md`. Python package `src/inspection/`: `data` (MVTec indexing, split, dataset, `load_subset`), `models/autoencoder.py` (also `gaussian_smooth`, `image_score` shared by all models), `models/patchcore.py`, `evaluation/metrics.py` (NumPy AUROC/AP with sklearn definitions, `evaluate`, stratified/paired bootstrap, binned pixel metrics), `evaluation/profiling.py` (latency, peak GPU memory, sizes), `evaluation/robustness.py` (`perturb`), `decision` (conformal p-values, `score_threshold`, `Policy`/`decide`, Clopper-Pearson, calibration-conditional FPR bound, beta-binomial exchangeability test, `evaluate_policy`), `inference` (`load_detector`, `preprocess`, `inspect`: the one inference path for app, robustness and latency), `utils` (`seed_everything`, `get_device`, `run_outputs`). `retrieval` and `multimodal` are empty stubs for optional future extensions.

## Environment (SSP Cloud / Onyxia, 15 GB NVIDIA GPU, 4-CPU quota, 16 GiB RAM)

The GPU model can change between restarts (Phase 0: A2, sm_86; 2026-12-11 later: Tesla T4, sm_75). Record `torch.cuda.get_device_name()` with every timing result, and don't compare timings across GPU types.

```bash
cd ~/work/industrial-inspection-ai
source scripts/env.sh          # every new shell: caches off the small volume, OMP_NUM_THREADS = CPU quota
bash scripts/setup_env.sh      # idempotent; rebuilds the venv from uv.lock (needed after any restart)
.venv/bin/python -m pytest -q  # expected on the GPU machine: 68 passed, 1 skipped
for c in bottle metal_nut transistor; do .venv/bin/python scripts/prepare_data.py --category $c --download; done   # only if data/raw is empty
```

- Only `~/work` persists across restarts (9.8 GB). The venv lives at `~/.venvs/industrial-inspection-ai` (`.venv` is a symlink) and caches in `~/.cache`; both vanish on restart. Never put the venv, uv cache or model weights on `~/work`.
- Without `scripts/env.sh`, PyTorch uses ~52 threads on a 4-CPU quota and CPU ops run ~14× slower.
- Run Python as `.venv/bin/python`. Notebooks use the kernel "Python (industrial-inspection-ai)".
- Dependencies: `uv add <pkg>` (dev: `uv add --dev`), then regenerate `requirements.txt`:
  `uv export --frozen --no-hashes --no-emit-project --format requirements-txt -o requirements.txt`.
  Python is pinned to 3.12; torch/torchvision come from the `pytorch-cu134` index.
- DataLoader `num_workers` ≤ 3.
- Metrics: use `inspection.evaluation.metrics` (`evaluate`, `auroc`, `average_precision`) for every model, so comparisons share one definition. Model scripts save per-image calibration and test scores in their `results/` JSON for CIs and Phase E.
- Experiment scripts after the benchmark: `calibrate.py` (configs/decision.yaml), `robustness.py` (configs/robustness.yaml), `latency.py`; each writes under `results/` and refuses to overwrite. Decision thresholds always come from `inspection.decision.score_threshold`, never `np.quantile`.
- Runs: model scripts take `--category` and `--run`, and write `results/<run>/<method>_<category>.json` plus `artifacts/<run>/{<method>,maps_<method>}_<category>.pt`. They refuse to replace an existing results file without `--overwrite`. A changed protocol gets a new run name (`benchmark_v2`, …); never overwrite a reported run. The 2026-12-11 bottle baseline files (`results/phaseA_*`, `phaseB_*`, `e1_bottle.json`, `artifacts/{autoencoder,patchcore}_bottle.pt`) keep their old names.

## Rules that must not be broken

1. **Data protocol** (PROJECT_PLAN.md §3). `train/good` is split into `fit` / `calibration` by the committed manifest `data/processed/splits/<category>.csv` (seed 42, fraction 0.2). The official **test** split is for final reporting only: never for training, thresholds, hyperparameters, model selection or any retrieval index. Read splits via `inspection.data.read_manifest` (it runs `check_manifest`). Don't regenerate a manifest with `--force` without the user's approval.
2. **No fabricated results.** Every number in docs, notebooks or `results/` must come from an actual run. Mark claims `[verified]`, `[assumption]`, `[decision]` or `[open]` as PROJECT_PLAN.md does. Don't claim published PatchCore benchmark numbers; call the implementation "PatchCore-style" unless the protocol matches the paper.
3. **Data license** (MVTec AD, CC BY-NC-SA 4.0). Raw images are git-ignored and must never be pushed to public storage. Notebook outputs embed downscaled images: ask before pushing them to a public remote.
4. **Secrets.** S3 credentials are injected as env vars; never print, log or commit their values (`tests/test_scripts.py` enforces this for the diagnostic). `.env` is git-ignored; `.env.example` holds names only.
5. **Ask first** before: pushing to the public GitHub repo (identity is set per repo with the GitHub noreply email, never `git config --global`; never commit the personal email); any paid API usage (e.g. a VLM API); deleting data or artifacts.

## Conventions

- Reusable logic goes in `src/inspection/`; notebooks (`notebooks/NN_topic.ipynb`) explain and call it. Scripts in `scripts/` add `src/` to `sys.path` and read `configs/default.yaml`; phase-specific configs (e.g. `configs/autoencoder.yaml`) may override it.
- Images: 256×256, bilinear + antialias, no crop; masks nearest and binary. `MVTecDataset` returns `[0,1]` images unless `mean`/`std` are given (ImageNet stats for pretrained backbones).
- Seeding: `inspection.utils.seed_everything`; device: `get_device` (`"cuda"` raises if unavailable instead of falling back).
- Tests: pytest under `tests/`; synthetic mini-categories for unit tests, real-data tests skip when the data is absent; mark GPU-only tests `@pytest.mark.gpu`.
- Outputs: checkpoints, memory banks and indexes go to `artifacts/` (git-ignored, meant for S3); small JSON/CSV metric summaries go to `results/` (committed); figures are git-ignored.
- Report image and pixel AUROC together with AP (defective pixels are ~5.8% of bottle test pixels).
- Docs and code comments are in English.

## Notebooks: writing, figures, rigour

Applies to every notebook in `notebooks/`. Before starting a new phase notebook, read the earlier ones and reuse their analyses and functions instead of repeating them.

**Writing (Markdown)**
- Simple, natural and concise. For each analysis, say why it is needed, then the result, observation and implication.
- Don't narrate the Python line by line. No long theory, repetitive summaries or generic statements.
- Use maths notation only when it makes the idea clearer.
- Write the interpretation text **after** running the cell, from its actual output. Re-execute the notebook end to end before finishing.

**Figures**
- Clean and scientific; every figure must answer a stated question. Drop redundant figures.
- Continuous distributions: prefer KDE curves when the sample supports them. For small samples or group comparisons, use ECDFs (the default here; SciPy is not installed). Use box plots, line plots, heatmaps or image grids when they answer the question better. Histograms are allowed but are not the default.
- Consistent colours: one fixed colour per entity (defect type, subset, model) across all figures. Use a sequential single-hue colormap for magnitudes, and a shared scale across panels that are meant to be compared. Never use two y-axes.
- Readable labels with units; legends without frames; `n` in legend labels where sample size matters.

**Rigour**
- Respect the splits (rule 1). Test images may be *looked at* to describe the data. They must never guide a model, hyperparameter or threshold choice, and descriptive test-set analyses must say so.
- Explain each preprocessing decision in one or two sentences.
- Report only verified numbers, from the executed outputs. Give sample sizes and intervals where the sets are small (see `01` §1 for the resolution of each split).
- Keep code simple and reproducible: seed via `seed_everything`, reuse `src/inspection` functions, and move logic used twice into the package.

## After meaningful work

1. Run the tests and, if relevant, re-execute changed notebooks end to end with the project kernel.
2. Add a dated entry to the top of PROGRESS.md: done, verified (with measured numbers), problems, limitations, next step. Update its status table.
3. Add decisions to PROJECT_PLAN.md §6 (decision log) and resolve items in §7 (open decisions).
4. Update MEMORY.md so it stays a short, correct snapshot (replace stale lines; don't append history).
