"""Calibrated decisions (experiment E3): conformal p-values and PASS / HUMAN REVIEW / REJECT policies,
evaluated for every detector and category.

Usage:
    .venv/bin/python scripts/calibrate.py            # configs/decision.yaml

Inputs are the per-image scores the benchmark scripts saved (results/<scores_from>/<method>_<category>.json):
calibration scores define the thresholds; test scores are used **only** to report what the fixed policies do.
Writes results/<run>/summary.json; refuses to replace it without --overwrite.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from inspection.decision import Policy, evaluate_policy, score_threshold  # noqa: E402

METHODS = ("autoencoder", "patchcore")


def load_scores(path: Path) -> dict:
    """Calibration scores, test scores, labels and defect types from a benchmark results file."""
    r = json.loads(path.read_text())
    paths = list(r["test_image_scores"])
    types = [Path(p).parts[2] for p in paths]  # <category>/test/<defect_type>/<file>.png
    return {"cal": np.array(r["calibration_image_scores"]), "test": np.array([r["test_image_scores"][p] for p in paths]),
            "labels": np.array([t != "good" for t in types]), "types": types}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "decision.yaml"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    base = yaml.safe_load((REPO / "configs" / "default.yaml").read_text())
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = REPO / base["paths"]["results"] / cfg["run"] / "summary.json"
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    level = cfg["confidence"]

    results = {}
    for m in METHODS:
        for c in base["dataset"]["categories"]:
            d = load_scores(REPO / base["paths"]["results"] / cfg["scores_from"] / f"{m}_{c}.json")
            entry = {"n_calibration": len(d["cal"]), "n_test_normal": int((~d["labels"]).sum()),
                     "n_test_defective": int(d["labels"].sum()), "policies": {}}
            for name, p in cfg["policies"].items():
                entry["policies"][name] = evaluate_policy(d["cal"], d["test"], d["labels"], Policy(**p), d["types"], level)
            # Naive empirical quantile vs the finite-sample (conformal) order statistic, and test normals above each
            entry["thresholds"] = {
                str(a): {"naive_quantile": float(np.quantile(d["cal"], 1 - a)), "conformal": score_threshold(d["cal"], a),
                         "test_normals_above_naive": int((d["test"][~d["labels"]] > np.quantile(d["cal"], 1 - a)).sum()),
                         "test_normals_above_conformal": int((d["test"][~d["labels"]] > score_threshold(d["cal"], a)).sum())}
                for a in (0.025, 0.05, 0.1, 0.2)}
            results[f"{m}/{c}"] = entry
            b = entry["policies"][cfg["default_policy"]]
            print(f"{m:11s} {c:10s} n_cal={entry['n_calibration']}  normal: false reject {b['normal_false_reject_rate']['x']}/"
                  f"{b['normal_false_reject_rate']['n']}, flagged {b['normal_flag_rate']['x']}  defective: missed "
                  f"{b['defect_miss_rate']['x']}/{b['defect_miss_rate']['n']}, rejected {b['defect_reject_rate']['x']}  "
                  f"review rate {b['review_rate']['rate']:.2f}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run": cfg["run"], "config": cfg, "results": results}, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
