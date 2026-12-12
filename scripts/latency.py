"""End-to-end latency of one inspection, as the app runs it (experiment E4): PNG decode, preprocessing, model,
p-value and decision, one image at a time.

Usage:
    source scripts/env.sh
    .venv/bin/python scripts/latency.py                 # GPU if available, plus CPU

Writes results/latency_v1.json (refuses to overwrite without --overwrite). Timings depend on the hardware: the
file records the GPU name and the CPU thread count. Images cycle through the calibration split.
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
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from inspection.data import read_manifest  # noqa: E402
from inspection.decision import Policy  # noqa: E402
from inspection.inference import METHODS, _extractor, inspect, load_detector  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=50, help="timed inspections per detector and device (after 5 warm-up)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out = REPO / "results" / "latency_v1.json"
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")

    base = yaml.safe_load((REPO / "configs" / "default.yaml").read_text())
    dec = yaml.safe_load((REPO / "configs" / "decision.yaml").read_text())
    policy = Policy(**dec["policies"][dec["default_policy"]])
    devices = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
    rows = []
    for c in base["dataset"]["categories"]:
        files = [REPO / base["paths"]["raw_data"] / s.image_path
                 for s in read_manifest(REPO / base["paths"]["splits"] / f"{c}.csv") if s.subset == "calibration"]
        for m in METHODS:
            for dev in devices:
                n = args.n if dev == "cuda" else max(10, args.n // 5)  # CPU PatchCore is slow; fewer calls
                det = load_detector(m, c, device=dev)
                t = {"decode": [], "preprocess": [], "model": [], "decision": [], "total": []}
                for k in range(5 + n):
                    t0 = time.perf_counter()
                    with Image.open(files[k % len(files)]) as im:
                        im.load()
                        decode = 1000 * (time.perf_counter() - t0)
                        r = inspect(det, im, policy)
                    if k >= 5:
                        t["decode"].append(decode)
                        for s in ("preprocess", "model", "decision"):
                            t[s].append(r["ms"][s])
                        t["total"].append(decode + r["ms"]["total"])
                row = {"category": c, "method": m, "device": dev, "n": n,
                       **{f"{s}_p50_ms": round(float(np.median(v)), 2) for s, v in t.items()},
                       "total_p95_ms": round(float(np.quantile(t["total"], 0.95)), 2)}
                rows.append(row)
                print(row)
                _extractor.cache_clear()
    out.write_text(json.dumps({
        "gpu": torch.cuda.get_device_name() if devices[0] == "cuda" else None,
        "cpu_threads": torch.get_num_threads(), "torch": torch.__version__,
        "note": "one image per call; decode = PNG decode at the original resolution; model includes host-device transfers",
        "rows": rows}, indent=1) + "\n")
    print(f"wrote {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
