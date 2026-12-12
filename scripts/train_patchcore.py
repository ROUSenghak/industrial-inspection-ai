"""Build the PatchCore-style memory bank from `fit`, score `calibration`, report image and pixel
AUROC / AP on the official test split, with bootstrap intervals and cost measurements.

Usage:
    source scripts/env.sh
    .venv/bin/python scripts/train_patchcore.py --category metal_nut       # configs/patchcore.yaml

Writes results/<run>/patchcore_<category>.json (committed) and, under artifacts/<run>/ (git-ignored),
the memory bank and the test anomaly maps. <run> comes from the config (`run`) or --run. An existing
results file is never replaced without --overwrite.

The test set is touched only after the memory bank is built; nothing in the method is tuned.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from inspection.data import IMAGENET_MEAN, IMAGENET_STD, load_subset, read_manifest  # noqa: E402
from inspection.evaluation.metrics import (  # noqa: E402
    bootstrap_image_metrics,
    bootstrap_indices,
    bootstrap_pixel_metrics,
    evaluate,
    metrics_from_counts,
    percentile_ci,
    pixel_histograms,
)
from inspection.evaluation.profiling import (  # noqa: E402
    file_mib,
    n_params,
    peak_mib,
    reset_peak,
    single_image_latency,
    sync,
)
from inspection.models.autoencoder import image_score  # noqa: E402
from inspection.models.patchcore import FeatureExtractor, PatchCore  # noqa: E402
from inspection.utils import get_device, run_outputs, seed_everything  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "patchcore.yaml"))
    ap.add_argument("--category", help="MVTec AD category (default: the config's)")
    ap.add_argument("--run", help="output subfolder under results/ and artifacts/ (default: the config's)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing results file")
    args = ap.parse_args()

    base = yaml.safe_load((REPO / "configs" / "default.yaml").read_text())
    cfg = yaml.safe_load(Path(args.config).read_text())
    cat, run = args.category or cfg["category"], args.run or cfg["run"]
    cfg["category"] = cat
    size, m = cfg["image_size"], cfg["model"]
    out = run_outputs(REPO, base, run, "patchcore", cat, args.overwrite)
    seed_everything(base["seed"])
    device = get_device(base["compute"]["device"])

    root = REPO / base["paths"]["raw_data"]
    samples = read_manifest(REPO / base["paths"]["splits"] / f"{cat}.csv")
    load = lambda s: load_subset(root, samples, s, size, base["compute"]["num_workers"], IMAGENET_MEAN, IMAGENET_STD)  # noqa: E731
    fit, cal = load("fit"), load("calibration")
    print(f"{cat}: fit {tuple(fit['image'].shape)}, calibration {tuple(cal['image'].shape)}, device {device}")

    model = PatchCore(FeatureExtractor(m["weights"]).to(device), m["coreset_ratio"], m["projection_dim"],
                      cfg["score"]["blur_sigma"], seed=base["seed"])
    reset_peak(device)
    sync(device)
    t0 = time.perf_counter()
    model.fit(fit["image"])
    sync(device)
    fit_seconds = time.perf_counter() - t0
    peak_fit = peak_mib(device)
    n_patches = len(fit["image"]) * (size // 8) ** 2
    print(f"memory bank {tuple(model.bank.shape)} from {n_patches} fit patches in {fit_seconds:.1f} s")

    cal_scores = image_score(model.anomaly_map(cal["image"])).numpy()
    torch.save({"bank": model.bank.cpu(), "config": cfg, "category": cat}, out["model"])

    # --- Test: reporting only, nothing below feeds back into the method.
    test = load("test")
    reset_peak(device)
    sync(device)
    t1 = time.perf_counter()
    maps = model.anomaly_map(test["image"])
    sync(device)
    ms_per_image = 1000 * (time.perf_counter() - t1) / len(maps)
    peak_b16 = peak_mib(device)
    reset_peak(device)
    latency = single_image_latency(model.anomaly_map, cal["image"], device)
    peak_b1 = peak_mib(device)

    s_img, y_img = image_score(maps).numpy(), test["label"].numpy()
    metrics = evaluate(s_img, y_img, maps.numpy(), test["mask"].numpy(), test["defect_type"])
    idx = bootstrap_indices(y_img, 2000, seed=base["seed"])
    pos, neg = pixel_histograms(maps.numpy(), test["mask"].numpy())
    boot = {**bootstrap_image_metrics(s_img, y_img, idx), **bootstrap_pixel_metrics(pos, neg, idx)}
    binned = dict(zip(("pixel_auroc", "pixel_ap"), (round(float(v), 4) for v in metrics_from_counts(pos.sum(0), neg.sum(0)))))
    print(json.dumps(metrics, indent=2))
    torch.save({"maps": maps, "image_path": test["image_path"]}, out["maps"])

    out["results"].write_text(json.dumps({
        "category": cat,
        "method": "patchcore",
        "run": run,
        "config": cfg,
        "seed": base["seed"],
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "n": {"fit": len(fit["image"]), "calibration": len(cal_scores), "test": len(y_img),
              "test_defective": int(y_img.sum())},
        "eval_resolution": size,
        "test_metrics": metrics,
        "test_metrics_ci95": {k: percentile_ci(v) for k, v in boot.items()},
        "n_bootstrap": len(idx),
        "pixel_metrics_binned": binned,
        "memory_bank": {"fit_patches": n_patches, "kept": len(model.bank), "dim": model.bank.shape[1]},
        "calibration_image_score_quantiles": {
            q: round(float(np.quantile(cal_scores, float(q))), 6) for q in ("0.5", "0.9", "0.99", "1.0")
        },
        "fit_seconds": round(fit_seconds, 1),
        "inference_ms_per_image_batch16": round(ms_per_image, 2),
        "latency_batch1": latency,
        "peak_fit_vram_mib": peak_fit,
        "peak_infer_vram_mib": {"batch16": peak_b16, "batch1": peak_b1},
        "model_size": {"backbone_parameters": n_params(model.extractor), "bank_mib": file_mib(out["model"])},
        "calibration_image_scores": [round(float(v), 6) for v in cal_scores],
        "test_image_scores": {p: round(float(v), 6) for p, v in zip(test["image_path"], s_img)},
    }, indent=1) + "\n")
    print(f"wrote {out['results'].relative_to(REPO)}, {out['model'].relative_to(REPO)}, {out['maps'].relative_to(REPO)}")


if __name__ == "__main__":
    main()
