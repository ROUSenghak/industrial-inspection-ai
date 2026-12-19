"""Display helpers for the Streamlit app: labels, fixed-scale anomaly rendering, charts and the saved-result tables.

Pure functions (no Streamlit calls) so they can be unit-tested without running the app.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import altair as alt
import matplotlib
import numpy as np
import pandas as pd

from inspection.decision import PASS, REJECT, REVIEW, Policy, conformal_pvalues, decide

COLORS = {PASS: "#2e7d32", REVIEW: "#b45309", REJECT: "#c62828"}  # white text passes WCAG AA on all three
NEUTRAL = "#8a8f98"  # readable on light and dark backgrounds
CMAP = "inferno"
TRUTH_RGB = (0.0, 0.9, 0.46)  # ground-truth outline, distinct from the red prediction overlay


def upload_id(payload: bytes) -> str:
    """Different uploads can share both the same filename and the same dimensions."""
    return sha256(payload).hexdigest()


def replay(run: dict, path: str, policy: Policy) -> dict:
    """Apply the existing policy to a saved test score using only that run's calibration set."""
    score = run["test_image_scores"][path]
    p = float(conformal_pvalues(run["calibration_image_scores"], [score])[0])
    return {"score": score, "p": p, "decision": str(decide([p], policy)[0])}


def policy_text(policy: Policy) -> str:
    low, high = policy.alpha_reject, policy.alpha_review
    review = f"Review if {low:g} < p ≤ {high:g}. " if low < high else ""
    return f"Reject if p ≤ {low:g}. {review}Pass if p > {high:g}."


def label(name: str) -> str:
    """Dataset identifier -> display label: ``metal_nut`` -> ``Metal nut``, ``good`` -> ``Normal``."""
    return "Normal" if name == "good" else name.replace("_", " ").capitalize()


def condition_label(spec: list | None) -> str:
    """Robustness condition spec ``[kind, value]`` -> display label."""
    if spec is None:
        return "Clean (reference)"
    kind, v = spec
    return {"brightness": f"Brightness ×{v:g}", "contrast": f"Contrast ×{v:g}", "blur": f"Blur σ = {v:g} px",
            "rotate": f"Rotation {v:g}°", "shift": f"Shift {v:g} px", "noise": f"Noise σ = {v:g}"}.get(kind, f"{kind} {v:g}")


def outcome(decision: str, defective: bool) -> tuple[str, str]:
    """System decision against the ground truth -> (sentence, Streamlit colour name)."""
    if defective:
        return {REJECT: ("Defect rejected", "green"), REVIEW: ("Defect caught and sent to review", "green"),
                PASS: ("Defect missed", "red")}[decision]
    return {PASS: ("Normal part passed", "green"), REVIEW: ("Normal part sent to review (false alarm)", "orange"),
            REJECT: ("Normal part rejected (false reject)", "red")}[decision]


def outline(mask: np.ndarray, width: int = 2) -> np.ndarray:
    """Boolean ring of ``width`` pixels just inside the edge of a binary mask."""
    m = mask.astype(bool)
    inner = m.copy()
    for _ in range(width):
        padded = np.pad(inner, 1, constant_values=False)
        inner &= padded[2:, 1:-1] & padded[:-2, 1:-1] & padded[1:-1, 2:] & padded[1:-1, :-2]
    return m & ~inner


def render(img: np.ndarray, amap: np.ndarray, t_review: float, t_reject: float,
           truth: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Heatmap and localization overlay, both on the detector's fixed scale (never normalized per image).

    Heatmap: ``[0, t_reject]`` mapped to the colormap, saturated above. Overlay: red only where the local score
    exceeds ``t_review``, more opaque towards ``t_reject``; ``truth`` (binary mask) adds a green outline.
    """
    heat = matplotlib.colormaps[CMAP](np.clip(amap / t_reject, 0, 1))[..., :3]
    span = t_reject - t_review
    a = np.clip((amap - t_review) / span, 0, 1) if span > 0 else (amap > t_reject).astype(float)
    a = (0.25 + 0.5 * a) * (amap > t_review)  # visible as soon as a pixel crosses the review threshold
    overlay = img * (1 - a[..., None]) + np.array([1.0, 0.0, 0.0]) * a[..., None]
    if truth is not None:
        overlay[outline(truth)] = TRUTH_RGB
    return heat, overlay


def colorbar(t_review: float, t_reject: float, n: int = 64) -> alt.Chart:
    """Horizontal colorbar of the heatmap scale, ticks at 0, the review threshold and the REJECT threshold."""
    edges = np.linspace(0, t_reject, n + 1)
    colors = [matplotlib.colors.to_hex(c) for c in matplotlib.colormaps[CMAP](np.linspace(0, 1, n))]
    df = pd.DataFrame({"a": edges[:-1], "b": edges[1:], "c": colors})
    axis = alt.Axis(values=sorted({0, t_review, t_reject}), format=".3g", title=None, labelFlush=True)
    return (alt.Chart(df).mark_rect()
            .encode(x=alt.X("a:Q", scale=alt.Scale(domain=[0, t_reject], nice=False), axis=axis), x2="b",
                    color=alt.Color("c:N", scale=None))
            .properties(height=52))


def threshold_chart(cal: list[float], score: float, t_review: float, t_reject: float, decision: str) -> alt.LayerChart:
    """This part's score against the calibration normals and the PASS / REVIEW / REJECT score bands."""
    lo, hi = min(min(cal), score), max(score, t_reject)
    pad = 0.06 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    x_scale = alt.Scale(domain=[lo, hi], nice=False, zero=False)
    zones = pd.DataFrame({"a": [lo, t_review, t_reject], "b": [t_review, t_reject, hi], "zone": [PASS, REVIEW, REJECT]})
    zones = zones[zones.a < zones.b]
    active = zones.zone.tolist()
    bands = alt.Chart(zones).mark_rect(opacity=0.18).encode(
        x=alt.X("a:Q", scale=x_scale, title="Anomaly score"), x2="b",
        color=alt.Color("zone:N", scale=alt.Scale(domain=active, range=[COLORS[d] for d in active]),
                        legend=alt.Legend(orient="top", title=None, symbolType="square")),
        tooltip=[alt.Tooltip("zone:N", title="Decision"), alt.Tooltip("a:Q", title="From", format=".4g")])
    normals = alt.Chart(pd.DataFrame({"s": cal})).mark_tick(color=NEUTRAL, thickness=1.5, size=26).encode(
        x=alt.X("s:Q", scale=x_scale), tooltip=alt.Tooltip("s:Q", title="Calibration normal", format=".4g"))
    part = pd.DataFrame({"s": [score], "t": [f"This part {score:.3g}"]})
    rule = alt.Chart(part).mark_rule(color=COLORS[decision], size=3).encode(x=alt.X("s:Q", scale=x_scale))
    left = score - lo < 0.3 * (hi - lo)
    text = alt.Chart(part).mark_text(align="left" if left else "right", dx=6 if left else -6, baseline="top", dy=2,
                                     fontWeight="bold", color=COLORS[decision]).encode(
        x=alt.X("s:Q", scale=x_scale), y=alt.value(0), text="t:N")
    return (bands + normals + rule + text).properties(height=165)


# --- Saved results (Performance tab) ---------------------------------------------------------------------------

def load_results(results: Path) -> dict:
    """Read the saved benchmark, calibration, robustness and latency results (nothing is recomputed)."""
    read = lambda p: json.loads(p.read_text())  # noqa: E731
    return {"benchmark": {p.stem: read(p) for p in (results / "benchmark_v1").glob("*.json")},
            "calibration": read(results / "calibration_v1" / "summary.json"),
            "robustness": {p.stem: read(p) for p in (results / "robustness_v1").glob("*.json")},
            "latency": read(results / "latency_v1.json")}


def detection_rows(res: dict, categories: list[str], detectors: dict[str, str]) -> list[dict]:
    summary = res["benchmark"]["summary"]
    rows = []
    for c in categories:
        for m, name in detectors.items():
            b = res["benchmark"][f"{m}_{c}"]
            tm, ci = b["test_metrics"], b["test_metrics_ci95"]["image_auroc"]
            rows.append({"Product": label(c), "Detector": name, "Image AUROC": tm["image_auroc"], "Image AP": tm["image_ap"],
                         "95% CI": f"{ci[0]:.3f} – {ci[1]:.3f}", "Pixel AUROC": tm["pixel_auroc"], "Pixel AP": tm["pixel_ap"],
                         "Set": "confirmatory" if c in summary["confirmatory"] else "exploratory"})
    return rows


def decision_rows(res: dict, categories: list[str], detectors: dict[str, str], policy: str) -> list[dict]:
    frac = lambda d: f"{d['x']}/{d['n']}"  # noqa: E731
    rows = []
    for c in categories:
        for m, name in detectors.items():
            p = res["calibration"]["results"][f"{m}/{c}"]["policies"][policy]
            rows.append({"Product": label(c), "Detector": name,
                         "Normals rejected": frac(p["normal_false_reject_rate"]),
                         "Normals not passed": frac(p["normal_flag_rate"]),
                         "Defects caught": frac(p["defect_detection_rate"]),
                         "Defect miss rate": p["defect_miss_rate"]["rate"],
                         "Review rate": p["review_rate"]["rate"]})
    return rows


def robustness_rows(res: dict, category: str, detectors: dict[str, str]) -> list[dict]:
    runs = {m: res["robustness"][f"{m}_{category}"]["conditions"] for m in detectors}
    rows = []
    for cond in next(iter(runs.values())):
        row = {"Condition": condition_label(next(iter(runs.values()))[cond]["spec"])}
        for m, conds in runs.items():
            k, d = "PC" if m == "patchcore" else "AE", conds[cond]
            row |= {f"{k} AUROC": d["metrics"]["image_auroc"],
                    f"{k} normals not passed": d["decisions"]["normal_flag_rate"]["rate"],
                    f"{k} defects missed": d["decisions"]["defect_miss_rate"]["rate"]}
        rows.append(row)
    return rows


def latency_rows(res: dict, detectors: dict[str, str]) -> list[dict]:
    return [{"Product": label(r["category"]), "Detector": detectors[r["method"]],
             "Device": "GPU" if r["device"] == "cuda" else "CPU",
             "Median (ms)": r["total_p50_ms"], "95th pct (ms)": r["total_p95_ms"], "Model (ms)": r["model_p50_ms"],
             "Decode (ms)": r["decode_p50_ms"]} for r in res["latency"]["rows"]]
