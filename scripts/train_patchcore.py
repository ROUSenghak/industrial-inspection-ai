"""Phase B: build the PatchCore-style memory bank from `fit`, score `calibration`,
report image and pixel AUROC / AP on the official test split.

Usage:
    source scripts/env.sh
    .venv/bin/python scripts/train_patchcore.py              # configs/patchcore.yaml

Writes artifacts/patchcore_<category>.pt (memory bank, git-ignored) and
results/phaseB_patchcore_<category>.json. The test set is touched only after the
memory bank is built; nothing in the method is tuned.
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
from inspection.evaluation.metrics import evaluate  # noqa: E402
from inspection.models.autoencoder import image_score  # noqa: E402
from inspection.models.patchcore import FeatureExtractor, PatchCore  # noqa: E402
from inspection.utils import get_device, seed_everything  # noqa: E402


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "patchcore.yaml"))
    args = ap.parse_args()

    base = yaml.safe_load((REPO / "configs" / "default.yaml").read_text())
    cfg = yaml.safe_load(Path(args.config).read_text())
    cat, size, m = cfg["category"], cfg["image_size"], cfg["model"]
    seed_everything(base["seed"])
    device = get_device(base["compute"]["device"])

    root = REPO / base["paths"]["raw_data"]
    samples = read_manifest(REPO / base["paths"]["splits"] / f"{cat}.csv")
    load = lambda s: load_subset(root, samples, s, size, base["compute"]["num_workers"], IMAGENET_MEAN, IMAGENET_STD)  # noqa: E731
    fit, cal = load("fit"), load("calibration")
    print(f"fit {tuple(fit['image'].shape)}, calibration {tuple(cal['image'].shape)}, device {device}")

    model = PatchCore(FeatureExtractor(m["weights"]).to(device), m["coreset_ratio"], m["projection_dim"],
                      cfg["score"]["blur_sigma"], seed=base["seed"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync(device)
    t0 = time.perf_counter()
    model.fit(fit["image"])
    sync(device)
    fit_seconds = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    n_patches = len(fit["image"]) * (size // 8) ** 2
    print(f"memory bank {tuple(model.bank.shape)} from {n_patches} fit patches in {fit_seconds:.1f} s")

    cal_scores = image_score(model.anomaly_map(cal["image"])).numpy()
    bank_path = REPO / base["paths"]["artifacts"] / f"patchcore_{cat}.pt"
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"bank": model.bank.cpu(), "config": cfg}, bank_path)

    # --- Test: reporting only, nothing below feeds back into the method.
    test = load("test")
    sync(device)
    t1 = time.perf_counter()
    maps = model.anomaly_map(test["image"])
    sync(device)
    ms_per_image = 1000 * (time.perf_counter() - t1) / len(maps)

    s_img, y_img = image_score(maps).numpy(), test["label"].numpy()
    metrics = evaluate(s_img, y_img, maps.numpy(), test["mask"].numpy(), test["defect_type"])
    print(json.dumps(metrics, indent=2))

    out = REPO / base["paths"]["results"] / f"phaseB_patchcore_{cat}.json"
    out.write_text(json.dumps({
        "category": cat,
        "config": cfg,
        "seed": base["seed"],
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "n": {"fit": len(fit["image"]), "calibration": len(cal_scores), "test": len(y_img),
              "test_defective": int(y_img.sum())},
        "eval_resolution": size,
        "test_metrics": metrics,
        "memory_bank": {"fit_patches": n_patches, "kept": len(model.bank), "dim": model.bank.shape[1]},
        "calibration_image_score_quantiles": {
            q: round(float(np.quantile(cal_scores, float(q))), 6) for q in ("0.5", "0.9", "0.99", "1.0")
        },
        "fit_seconds": round(fit_seconds, 1),
        "inference_ms_per_image_batch16": round(ms_per_image, 2),
        "peak_fit_vram_mib": round(peak_mib, 1) if peak_mib else None,
        "calibration_image_scores": [round(float(v), 6) for v in cal_scores],
        "test_image_scores": {p: round(float(v), 6) for p, v in zip(test["image_path"], s_img)},
    }, indent=1) + "\n")
    print(f"wrote {out.relative_to(REPO)} and {bank_path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
