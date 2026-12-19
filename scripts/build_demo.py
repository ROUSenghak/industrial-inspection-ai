"""Build a self-contained, private walkthrough from the existing benchmark notebook and JSON files."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inspection.decision import Policy, conformal_pvalues, decide  # noqa: E402

# The viewports in the template are specific to the two plotted grids in this notebook revision.
NOTEBOOK_BLOB = "bf20c7143f9675c15fcacd10465ea344c91b6c06"
METHODS = ("autoencoder", "patchcore")


def build() -> str:
    notebook = (ROOT / "notebooks/04_benchmark.ipynb").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha1(f"blob {len(notebook)}\0".encode() + notebook).hexdigest() != NOTEBOOK_BLOB:
        raise ValueError("The benchmark notebook changed. Verify grid positions and sample order before exporting.")
    cells = json.loads(notebook)["cells"]
    summary = json.loads((ROOT / "results/calibration_v1/summary.json").read_text())
    policies = summary["config"]["policies"]
    data = {"policies": policies, "figures": {}, "examples": [], "counts": {}}

    for category, cell in [("metal_nut", 22), ("transistor", 23)]:
        png = cells[cell]["outputs"][0]["data"]["image/png"]
        if struct.unpack(">II", base64.b64decode(png)[16:24]) != (849, 1658):
            raise ValueError("Unexpected notebook figure dimensions")
        data["figures"][category] = png
        runs = {}
        data["counts"][category] = {}
        for method in METHODS:
            runs[method] = json.loads((ROOT / f"results/benchmark_v1/{method}_{category}.json").read_text())
            saved = summary["results"][f"{method}/{category}"]["policies"]
            data["counts"][category][method] = {name: saved[name]["counts"] for name in policies}

        # Reproduce picks_for in notebook 04, then use the exact same row for the image and both maps.
        paths = list(runs["autoencoder"]["test_image_scores"])
        if paths != list(runs["patchcore"]["test_image_scores"]):
            raise ValueError("Detector test orders differ")
        types = np.array([p.split("/")[2] for p in paths])
        rng = np.random.default_rng(42)
        picks = [int(rng.choice(np.flatnonzero(types == d))) for d in sorted(set(types) - {"good"})]
        for run in runs.values():
            picks.append(min(np.flatnonzero(types != "good"), key=lambda i: run["test_image_scores"][paths[i]]))
        for row, i in enumerate(picks):
            entry = {"product": category, "row": row, "path": paths[i]}
            for method, run in runs.items():
                score = run["test_image_scores"][paths[i]]
                cal = run["calibration_image_scores"]
                p = float(conformal_pvalues(cal, [score])[0])
                entry[method] = {"p": p, "n": len(cal), "score": score, "ratio": score / max(cal),
                                 "decision": {k: str(decide([p], Policy(**v))[0]) for k, v in policies.items()}}
            data["examples"].append(entry)

    template = (ROOT / "app/replay.html").read_text()
    return template.replace("__BENCHMARK__", json.dumps(data, separators=(",", ":")).replace("<", r"\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New .html file for private use outside the repository")
    dest = parser.parse_args().output.resolve()
    if dest.is_relative_to(ROOT) or dest.suffix.lower() != ".html":
        parser.error("Choose an HTML file outside the repository. It includes MVTec figures.")
    html = build()
    with dest.open("x", encoding="utf-8") as f:
        f.write(html)
    print(f"Open {dest} in a browser. The demo needs no network connection.")
