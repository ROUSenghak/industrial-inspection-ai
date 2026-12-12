# Industrial Inspection AI

An industrial visual inspection system built on the [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) dataset. It:

1. **detects** defective products with models fitted on normal images only: a CNN autoencoder trained from scratch (reconstruction), a PatchCore-style detector (nearest neighbour on pretrained features) and, time permitting, PaDiM (a Gaussian model of pretrained patch features),
2. **localizes** suspicious regions with pixel-level anomaly maps,
3. **benchmarks** the detectors on three product categories (bottle, metal_nut, transistor) with confidence intervals, per-defect results and cost,
4. **tests robustness** to plausible acquisition changes (illumination, blur, small misalignment),
5. **decides** PASS / HUMAN REVIEW / REJECT from thresholds and conformal p-values calibrated on held-out normal images, never on the test set,
6. **presents** everything in a Streamlit inspection application with operator feedback and history.

It is a personal master's-level engineering project: the emphasis is on understanding each method, honest evaluation and a finished system.

> **Status (2026-12-12):** the autoencoder and PatchCore-style detectors are benchmarked on three categories (protocol `benchmark_v1`). On the two categories that played no part in method choice (metal_nut, transistor), PatchCore-style reaches a macro image AUROC of 0.963 [95% CI 0.932–0.986] and pixel AUROC 0.980; the from-scratch autoencoder reaches 0.595 and 0.828 ([notebooks/04_benchmark.ipynb](notebooks/04_benchmark.ipynb)). Next: PaDiM, calibration and decisions, robustness, app. See [PROGRESS.md](PROGRESS.md) for the current state and [PROJECT_PLAN.md](PROJECT_PLAN.md) for the roadmap.

## Quickstart (SSP Cloud / Linux with NVIDIA GPU)

```bash
cd ~/work/industrial-inspection-ai
source scripts/env.sh                       # caches off the small volume, CPU thread count
bash scripts/setup_env.sh                   # builds the venv from uv.lock (~1 min with warm cache)
.venv/bin/python scripts/env_diagnostic.py --network
.venv/bin/python scripts/torch_smoke_test.py
.venv/bin/python -m pytest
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
configs/        YAML configurations (seeds, paths, splits, hyperparameters)
data/raw/       MVTec AD (git-ignored, never redistributed)
data/processed/ derived splits / caches (git-ignored)
notebooks/      learning and experiments; reusable logic lives in src/
src/inspection/ the package: data, models, evaluation, decision (retrieval, multimodal: optional future stubs)
app/            Streamlit application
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
