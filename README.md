# Industrial Inspection AI

Can a detector trained on normal parts catch a defect it has never seen? This project compares a convolutional
autoencoder with a PatchCore-style detector on [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad).
It localizes suspected defects and routes parts to PASS, HUMAN REVIEW or REJECT. A separate set of normal images
sets the decision thresholds. The test set measures missed defects, false alarms and review workload.

[Demo walkthrough](docs/demo.md) · [Technical report](docs/technical_report.md) · [Interview guide](docs/interview_guide.md)

## Try the demo

- **Offline presentation.** Open the exported HTML in a browser. It contains 12 annotated cases with both heatmaps,
  three decision policies and full test counts for metal nuts and transistors. It replays saved predictions.
  The [export instructions](docs/demo.md) need only the existing notebook and saved results in this checkout.
  The generated file contains MVTec figures and stays outside Git.
- **Explore all 298 test cases.** From a clean checkout, use the commands below. The Streamlit app opens in
  Saved scores mode without training, raw images, PyTorch or a GPU. It uses the original calibration scores,
  supports blind samples and reveals ground truth on request.
- **Inspect a new image.** See [live inspection](#inspection-app) for model and data requirements.

```bash
python3.12 -m venv .venv-demo
.venv-demo/bin/python -m pip install streamlit==1.68.0 matplotlib numpy pandas pillow pyyaml altair
.venv-demo/bin/python -m streamlit run app/streamlit_app.py
```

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
  category. REJECT can only mean "above every calibration normal" (min p ≈ 0.023). Under exchangeable normal scores with no ties, the marginal false-reject rate is about 2.3%.
  Under independent, identically distributed continuous scores, the 95% upper bound for a fixed calibration draw is about 7%. The p-value is a rank, not a probability of defect.
- **Robustness** ([06_robustness](notebooks/06_robustness.ipynb)): PatchCore's ranking survives mild lighting and focus
  changes, but fixed thresholds do not. Blur σ = 2 px or noise σ = 0.05 sends every normal part to review or reject (it
  fails safe), while the autoencoder fails unsafe. On transistor, normal scores are dominated by the image border.
- **Benchmark** ([04_benchmark](notebooks/04_benchmark.ipynb)), models explained in [02](notebooks/02_autoencoder.ipynb)
  and [03](notebooks/03_patchcore.ipynb), data in [01](notebooks/01_dataset_exploration.ipynb).

## Inspection app

Use a machine with the project environment for live inference. The default live run is `benchmark_v1`.
The app needs the checkpoint or memory bank and calibration JSON from the **same run**. PatchCore-style
also needs the WideResNet weights. Test images and annotations are local. With a model but no local images,
upload a matching part or select Saved scores.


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

Live inspections and verdicts are appended to `app/data/*.csv` (git-ignored). Replays never write to these logs. Display helpers live in `app/ui.py`; the theme colour is
in `.streamlit/config.toml` (read when the app is started from the repository root).

## Quickstart (SSP Cloud / Linux with NVIDIA GPU)

```bash
cd ~/work/industrial-inspection-ai
source scripts/env.sh                       # caches off the small volume, CPU thread count
bash scripts/setup_env.sh                   # builds the venv from uv.lock (~1 min with warm cache)
.venv/bin/python scripts/env_diagnostic.py --network
.venv/bin/python scripts/torch_smoke_test.py
.venv/bin/python -m pytest -q
```

Then get the data (bottle 156 MB, metal_nut 157 MB, transistor 384 MB; SHA-256 checked) and the committed split manifests:
```bash
for c in bottle metal_nut transistor; do .venv/bin/python scripts/prepare_data.py --category $c --download; done
```

For a new live run, use a fresh name. The benchmark JSON files already exist in a clean clone, so training
with the default name would stop to protect the published results. The example below trains both models
for one product. Repeat for other categories if needed.
```bash
export INSPECTION_RUN=demo_v1
.venv/bin/python scripts/train_patchcore.py --category bottle --run "$INSPECTION_RUN"
.venv/bin/python scripts/train_autoencoder.py --category bottle --run "$INSPECTION_RUN"
.venv/bin/streamlit run app/streamlit_app.py
```

Set `INSPECTION_RUN` in the launch shell whenever you want that separate live run. Its model and scores
are in `artifacts/demo_v1/` and `results/demo_v1/`. The Performance tab and Saved scores continue to
show the committed benchmark. For the original experiments see the [technical report](docs/technical_report.md).
Keep the original results intact and use separate run names for new experiments.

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
artifacts/      checkpoints, memory banks, indexes (git-ignored)
results/        small metric summaries (committed); figures git-ignored
```

## Storage strategy

| What | Where | Survives restart? |
|---|---|---|
| Code, configs, docs, small result summaries | Git remote | yes |
| Repo working copy, dataset, current artifacts | `~/work` persistent volume (9.8 GB) | yes, until the service is **deleted** |
| Optional backup of data and artifacts | Private S3 if configured | Only after a verified upload |
| venv, uv cache, model weights (HF / torch hub) | `~/.venvs`, `~/.cache` (container disk) | no, rebuilt by `setup_env.sh` / re-downloaded |

## Data and license

MVTec AD is distributed under its own license (CC BY-NC-SA 4.0 at the time of writing; check the official page). The raw images are **not** included in this repository and must not be pushed to public storage. Download them from the official source.
