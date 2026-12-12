# Industrial Inspection AI

An industrial visual inspection system built on the [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) dataset. It:

1. **detects** defective products with models fitted on normal images only: a CNN autoencoder trained from scratch (reconstruction) and a PatchCore-style detector (nearest neighbour on pretrained features),
2. **localizes** suspicious regions with pixel-level anomaly maps,
3. **benchmarks** the detectors on three product categories (bottle, metal_nut, transistor) with confidence intervals, per-defect results and cost,
4. **tests robustness** to plausible acquisition changes (illumination, blur, small misalignment),
5. **decides** PASS / HUMAN REVIEW / REJECT from thresholds and conformal p-values calibrated on held-out normal images, never on the test set,
6. **presents** everything in a Streamlit inspection application with operator feedback and history.

It is a personal master's-level engineering project: the emphasis is on understanding each method, honest evaluation and a finished system.

> **Status (2026-12-12): complete.** Benchmark, calibrated decisions, robustness study and app are implemented, tested
> (60 tests) and documented. PaDiM, planned as optional, was not implemented. Full write-up:
> [docs/technical_report.md](docs/technical_report.md); interview preparation: [docs/interview_guide.md](docs/interview_guide.md).

## Results at a glance

All numbers from `results/` (Tesla T4, 256 px). Test sets were used only for reporting; every protocol was frozen in a
config before its test results existed. Bottle is exploratory (it influenced the choice of detector), metal_nut and
transistor are confirmatory.

| | Autoencoder | PatchCore-style |
|---|---|---|
| Image AUROC, macro over metal_nut + transistor [95% CI] | 0.595 [0.503, 0.685] | **0.963 [0.932, 0.986]** |
| Pixel AUROC / pixel AP, same macro | 0.828 / 0.284 | 0.980 / 0.761 |
| `balanced` policy: defects caught (bottle / metal_nut / transistor) | 70% / 13% / 38% | **100% / 100% / 90%** |
| `balanced` policy: normal parts falsely rejected | 0/20, 1/22, 1/60 | 0/20, 2/22, 4/60 |
| End-to-end inspection, p50 (GPU / 4 CPU threads) | 31–68 / 40–80 ms | 51–101 / 337–380 ms |

- **Decisions** ([05_calibration](notebooks/05_calibration.ipynb)): split-conformal p-values on 42–44 held-out normals per
  category. REJECT can only mean "above every calibration normal" (min p ≈ 0.023). Its false-reject rate is 2.3% on
  average and at most about 7% with 95% confidence. The p-value is a rank, not a probability of defect.
- **Robustness** ([06_robustness](notebooks/06_robustness.ipynb)): PatchCore's ranking survives mild lighting and focus
  changes, but fixed thresholds do not. Blur σ = 2 px or noise σ = 0.05 sends every normal part to review or reject (it
  fails safe), while the autoencoder fails unsafe. On transistor, normal scores are dominated by the image border.
- **Benchmark** ([04_benchmark](notebooks/04_benchmark.ipynb)), models explained in [02](notebooks/02_autoencoder.ipynb)
  and [03](notebooks/03_patchcore.ipynb), data in [01](notebooks/01_dataset_exploration.ipynb).

## Inspection app

```bash
source scripts/env.sh
.venv/bin/streamlit run app/streamlit_app.py --server.port 8501
```
Then open http://localhost:8501 (on SSP Cloud, through the service's port forwarding or the VS Code proxy, e.g.
`https://<your-vscode-url>/proxy/8501/`). Choose a product, a detector and a policy in the sidebar, then a test sample
(blind by default, or filtered by defect type) or an uploaded image. Three tabs:

- **Inspection**: the decision with its score, conformal p-value and warm latency; the original image, the defect
  localization (red above the review threshold) and the anomaly map with a numerical colorbar, all on the detector's
  fixed scale (never stretched per image); the part's score against the held-out normals and the decision bands. The
  ground truth (label and mask outline) can be revealed after inspection. The operator records an explicit verdict.
- **Performance**: the saved `benchmark_v1`, `calibration_v1`, `robustness_v1` and `latency_v1` results, read as is.
- **Methodology**: the autoencoder, PatchCore-style detector and conformal calibration in a few paragraphs.

Inspections and verdicts are appended to `app/data/*.csv` (git-ignored). It needs `artifacts/benchmark_v1/` (rebuilt
by the training commands below) and the committed `results/`. Display helpers live in `app/ui.py`; the theme colour is
in `.streamlit/config.toml` (read when the app is started from the repository root).

## Quickstart (SSP Cloud / Linux with NVIDIA GPU)

```bash
cd ~/work/industrial-inspection-ai
source scripts/env.sh                       # caches off the small volume, CPU thread count
bash scripts/setup_env.sh                   # builds the venv from uv.lock (~1 min with warm cache)
.venv/bin/python scripts/env_diagnostic.py --network
.venv/bin/python scripts/torch_smoke_test.py
.venv/bin/python -m pytest -q                # 60 passed, 1 skipped on the GPU machine
```

Then get the data (bottle 156 MB, metal_nut 157 MB, transistor 384 MB; SHA-256 checked) and the committed split manifests:
```bash
for c in bottle metal_nut transistor; do .venv/bin/python scripts/prepare_data.py --category $c --download; done
```

Train and evaluate the detectors, one model per category (protocol `benchmark_v1`; autoencoder about 2.5 min, PatchCore-style about 1 min per category on a T4):
```bash
for c in bottle metal_nut transistor; do
  .venv/bin/python scripts/train_patchcore.py --category $c     # configs/patchcore.yaml (downloads WideResNet-50 weights once)
  .venv/bin/python scripts/train_autoencoder.py --category $c   # configs/autoencoder.yaml
done
```
Results go to `results/benchmark_v1/` (committed), checkpoints, memory banks and test maps to `artifacts/benchmark_v1/`. An existing result is never replaced without `--overwrite`.

Then the decision, robustness and latency experiments (each writes under `results/`):
```bash
.venv/bin/python scripts/calibrate.py     # calibration_v1: conformal policies (seconds, no GPU)
.venv/bin/python scripts/robustness.py    # robustness_v1: 12 perturbations x 2 detectors x 3 categories (about 6 min)
.venv/bin/python scripts/latency.py       # latency_v1: end-to-end inspection time, GPU and CPU
```

Run `source scripts/env.sh` in **every new terminal**. Among other things it sets `OMP_NUM_THREADS` to the container CPU quota. Without it PyTorch spawns one thread per host core and CPU operations run about 14× slower (measured in Phase 0).

**After a service restart:** only `~/work` survives. Re-run the first three commands; the venv and caches are rebuilt automatically.

**Without uv (plain pip):**
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu134
pip install -e . --no-deps
```
`requirements.txt` is generated from `uv.lock`. After any `uv add`, regenerate it with
`uv export --frozen --no-hashes --no-emit-project --format requirements-txt -o requirements.txt`.

## Repository layout

```
configs/        YAML configurations: paths and seed, detectors, decision policies, robustness perturbations
data/raw/       MVTec AD (git-ignored, never redistributed)
data/processed/ derived splits / caches (git-ignored)
notebooks/      learning and experiments; reusable logic lives in src/
src/inspection/ the package: data, models, evaluation (metrics, profiling, robustness), decision, inference
                (retrieval, multimodal: empty stubs for optional future extensions)
app/            Streamlit application (streamlit_app.py) and its display helpers (ui.py)
docs/           technical report and interview guide
scripts/        environment setup, diagnostics, CLI entry points
tests/          pytest suite
artifacts/      checkpoints, memory banks, indexes (git-ignored, synced to S3)
results/        small metric summaries (committed); figures git-ignored
```

## Storage strategy

| What | Where | Survives restart? |
|---|---|---|
| Code, configs, docs, small result summaries | Git remote | yes |
| Repo working copy, dataset, current artifacts | `~/work` persistent volume (9.8 GB) | yes, until the service is **deleted** |
| Dataset archive, checkpoints, memory banks, figures | S3 (SSP Cloud MinIO), private | yes |
| venv, uv cache, model weights (HF / torch hub) | `~/.venvs`, `~/.cache` (container disk) | no, rebuilt by `setup_env.sh` / re-downloaded |

## Data and license

MVTec AD is distributed under its own license (CC BY-NC-SA 4.0 at the time of writing; check the official page). The raw images are **not** included in this repository and must not be pushed to public storage. Download them from the official source.
