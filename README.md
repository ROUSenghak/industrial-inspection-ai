# Industrial Inspection AI

An industrial visual inspection system built on the [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) dataset. It:

1. **detects** anomalous products from models fitted on normal images only (a CNN autoencoder baseline and PatchCore),
2. **localizes** suspicious regions with pixel-level anomaly maps,
3. **retrieves** similar normal reference images for visual comparison,
4. **explains** suspected defects with a vision-language model grounded in that visual evidence,
5. **decides** PASS / HUMAN REVIEW / REJECT with thresholds calibrated independently of the test set,
6. **presents** everything in a Streamlit application with operator feedback and history.

The VLM supports the inspection, but the anomaly scores and the calibrated policy make the decision.

> **Status:** Phase 0 (environment), Day 1 (bottle data, split, exploration) the Phase A autoencoder baseline and the Phase B PatchCore-style detector on bottle are complete. On the bottle test set, PatchCore-style reaches image AUROC 1.000 and pixel AUROC 0.987; the autoencoder reaches 0.926 and 0.879 (see [PROGRESS.md](PROGRESS.md)). See [PROGRESS.md](PROGRESS.md) for the current state and [PROJECT_PLAN.md](PROJECT_PLAN.md) for the roadmap.

## Quickstart (SSP Cloud / Linux with NVIDIA GPU)

```bash
cd ~/work/industrial-inspection-ai
source scripts/env.sh                       # caches off the small volume, CPU thread count
bash scripts/setup_env.sh                   # builds the venv from uv.lock (~1 min with warm cache)
.venv/bin/python scripts/env_diagnostic.py --network
.venv/bin/python scripts/torch_smoke_test.py
.venv/bin/python -m pytest
```

Then get the data (bottle, 156 MB) and its split manifest:
```bash
.venv/bin/python scripts/prepare_data.py --category bottle --download
```

Train and evaluate the two detectors (autoencoder about 2.5 min on a T4):
```bash
.venv/bin/python scripts/train_autoencoder.py   # configs/autoencoder.yaml
.venv/bin/python scripts/train_patchcore.py      # configs/patchcore.yaml, about 45 s (downloads WideResNet-50 weights once)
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
configs/        YAML configurations (seeds, paths, splits, hyperparameters)
data/raw/       MVTec AD (git-ignored, never redistributed)
data/processed/ derived splits / caches (git-ignored)
notebooks/      learning and experiments; reusable logic lives in src/
src/inspection/ the package: data, models, retrieval, multimodal, evaluation, decision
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
