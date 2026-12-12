"""Robustness to acquisition changes (experiment E2): score perturbed test images with the clean models and
the clean calibration policy, and measure the change in detection, localization and decisions.

Usage:
    source scripts/env.sh
    .venv/bin/python scripts/robustness.py                      # all methods and categories, configs/robustness.yaml
    .venv/bin/python scripts/robustness.py --method patchcore --category transistor

For each detector and category, writes results/<run>/<method>_<category>.json with, per condition (clean + each
perturbation): image / pixel AUROC and AP, the paired bootstrap CI of the image AUROC change, decisions of the fixed
policy, and per-image scores. The clean condition is re-scored from the saved artifacts and checked against the
benchmark scores (reproducibility). Nothing is fitted or tuned on perturbed data.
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

from inspection.data import load_subset, read_manifest  # noqa: E402
from inspection.decision import Policy, evaluate_policy  # noqa: E402
from inspection.evaluation.metrics import bootstrap_image_metrics, bootstrap_indices, evaluate, percentile_ci  # noqa: E402
from inspection.evaluation.robustness import perturb  # noqa: E402
from inspection.inference import METHODS, load_detector  # noqa: E402
from inspection.utils import seed_everything  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "robustness.yaml"))
    ap.add_argument("--method", choices=[*METHODS, "all"], default="all")
    ap.add_argument("--category", default="all")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    base = yaml.safe_load((REPO / "configs" / "default.yaml").read_text())
    cfg = yaml.safe_load(Path(args.config).read_text())
    dec = yaml.safe_load((REPO / "configs" / "decision.yaml").read_text())
    policy = Policy(**dec["policies"][cfg["policy"]])
    seed_everything(base["seed"])
    methods = METHODS if args.method == "all" else [args.method]
    cats = base["dataset"]["categories"] if args.category == "all" else [args.category]
    out_dir = REPO / base["paths"]["results"] / cfg["run"]
    out_dir.mkdir(parents=True, exist_ok=True)

    for c in cats:
        samples = read_manifest(REPO / base["paths"]["splits"] / f"{c}.csv")
        test = load_subset(REPO / base["paths"]["raw_data"], samples, "test", 256, base["compute"]["num_workers"])
        y, types = test["label"].numpy(), test["defect_type"]
        idx = bootstrap_indices(y, 2000, seed=base["seed"])
        for m in methods:
            out = out_dir / f"{m}_{c}.json"
            if out.exists() and not args.overwrite:
                print(f"skip {out.relative_to(REPO)} (exists; --overwrite to replace)")
                continue
            det = load_detector(m, c, cfg["models_from"])
            bench = json.loads((REPO / "results" / cfg["models_from"] / f"{m}_{c}.json").read_text())
            conditions = {"clean": None, **cfg["perturbations"]}
            res, clean_boot, clean_scores = {}, None, None
            t0 = time.perf_counter()
            for name, spec in conditions.items():
                imgs, masks = (test["image"], test["mask"]) if spec is None else perturb(test["image"], test["mask"], *spec, seed=cfg["noise_seed"])
                maps, s = det.score(imgs)
                s = s.numpy()
                if spec is None:  # reproducibility: the artifacts give back the benchmark's scores
                    ref = np.array([bench["test_image_scores"][p] for p in test["image_path"]])
                    assert np.allclose(s, ref, rtol=1e-4, atol=1e-6), f"{m}/{c}: clean scores differ from benchmark_v1"
                    clean_scores, clean_boot = s, bootstrap_image_metrics(s, y, idx)["image_auroc"]
                metrics = evaluate(s, y, maps.numpy(), masks.numpy(), types)
                d_auc = bootstrap_image_metrics(s, y, idx)["image_auroc"] - clean_boot
                pol = evaluate_policy(det.calibration_scores, s, y, policy, types)
                res[name] = {
                    "spec": spec, "metrics": metrics,
                    "image_auroc_change_ci95": percentile_ci(d_auc),
                    # paired: how the score of the same image changes (ratio to its clean score)
                    "median_score_ratio": {"normal": round(float(np.median(s[y == 0] / clean_scores[y == 0])), 4),
                                           "defective": round(float(np.median(s[y == 1] / clean_scores[y == 1])), 4)},
                    "decisions": {k: pol[k] for k in ("counts", "normal_false_reject_rate", "normal_flag_rate",
                                                      "defect_detection_rate", "defect_miss_rate", "review_rate")},
                    "image_scores": [round(float(v), 6) for v in s],
                }
                print(f"{m:11s} {c:10s} {name:15s} AUROC img {metrics['image_auroc']:.3f} pix {metrics['pixel_auroc']:.3f}  "
                      f"normal flagged {pol['normal_flag_rate']['x']:2d}/{pol['normal_flag_rate']['n']}  "
                      f"defects missed {pol['defect_miss_rate']['x']:2d}/{pol['defect_miss_rate']['n']}")
            out.write_text(json.dumps({
                "category": c, "method": m, "run": cfg["run"], "config": cfg, "policy": cfg["policy"],
                "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                "seconds": round(time.perf_counter() - t0, 1), "image_path": test["image_path"],
                "labels": y.tolist(), "conditions": res}, indent=1) + "\n")
            print(f"wrote {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
