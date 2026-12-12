"""Industrial inspection demo: anomaly map, conformal p-value and PASS / HUMAN REVIEW / REJECT.

Run from the repository root:
    source scripts/env.sh && .venv/bin/streamlit run app/streamlit_app.py

Tabs: Inspection (live), Performance (saved benchmark_v1 / calibration_v1 / robustness_v1 / latency_v1 results, read
as is) and Methodology. Needs artifacts/benchmark_v1/. Inspections and operator verdicts are appended to two CSV
files in app/data/ (git-ignored; override the folder with INSPECTION_APP_DATA).
"""

from __future__ import annotations

import csv
import io
import os
import random
import sys
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
import yaml
from PIL import Image, UnidentifiedImageError

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(Path(__file__).parent)]

import ui  # noqa: E402
from inspection.data import read_manifest  # noqa: E402
from inspection.decision import PASS, REJECT, REVIEW, Policy, score_threshold  # noqa: E402
from inspection.inference import inspect, load_detector  # noqa: E402

BASE = yaml.safe_load((REPO / "configs" / "default.yaml").read_text())
DECISION_CFG = yaml.safe_load((REPO / "configs" / "decision.yaml").read_text())
RAW = REPO / BASE["paths"]["raw_data"]
DATA_DIR = Path(os.environ.get("INSPECTION_APP_DATA", REPO / "app" / "data"))
CATEGORIES = BASE["dataset"]["categories"]
DETECTORS = {"patchcore": "PatchCore-style", "autoencoder": "Autoencoder (baseline)"}
POLICIES = {"balanced": "Balanced", "cautious": "Cautious (wider review band)", "binary": "Binary (no review band)"}
VERDICTS = ["Part is normal", "Part is defective"]
INSPECTION_FIELDS = ["id", "time", "category", "detector", "policy", "image", "score", "p_value", "decision",
                     "latency_ms", "device"]
FEEDBACK_FIELDS = ["id", "time", "operator_verdict", "comment"]


@st.cache_resource(show_spinner="Loading detector...")
def get_detector(method: str, category: str):
    """Detector plus its cold-start time: the first call pays CUDA / cuDNN initialization (~0.4 s on a T4), so it
    runs here on a blank image and every inspection the operator sees is a warm one."""
    det = load_detector(method, category, "benchmark_v1")
    blank = Image.new("RGB", (det.image_size, det.image_size))
    return det, inspect(det, blank, Policy(**DECISION_CFG["policies"][DECISION_CFG["default_policy"]]))["ms"]["total"]


@st.cache_data
def test_samples(category: str) -> list[tuple[str, str | None, str]]:
    """Official test images as ``(image_path, mask_path, defect_type)``, in a fixed shuffled order so that the
    sample number does not reveal the label."""
    out = [(s.image_path, s.mask_path, s.defect_type)
           for s in read_manifest(REPO / BASE["paths"]["splits"] / f"{category}.csv") if s.subset == "test"]
    random.Random(0).shuffle(out)
    return out


@st.cache_data
def saved_results() -> dict:
    return ui.load_results(REPO / "results")


def append_csv(name: str, fields: list[str], row: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / name
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)


st.set_page_config(page_title="Visual inspection", layout="wide")
st.html("""<style>
[data-testid="stMainBlockContainer"] {padding-top: 2.2rem; padding-bottom: 1.5rem}
[data-testid="stMetricValue"] {font-size: 1.5rem}
h1 {font-size: 1.6rem !important; padding-bottom: 0 !important}
</style>""")

# --- Sidebar: setup -----------------------------------------------------------------------------------------
st.sidebar.markdown("**Station setup**")
category = st.sidebar.selectbox("Product", CATEGORIES, format_func=ui.label, key="category")
method = st.sidebar.selectbox("Detector", list(DETECTORS), format_func=DETECTORS.get, key="detector")
policies = list(DECISION_CFG["policies"])
policy_name = st.sidebar.selectbox("Decision policy", policies, index=policies.index(DECISION_CFG["default_policy"]),
                                   format_func=lambda p: POLICIES.get(p, ui.label(p)), key="policy")
policy = Policy(**DECISION_CFG["policies"][policy_name])
st.sidebar.caption(f"REJECT if p ≤ {policy.alpha_reject}, HUMAN REVIEW if p ≤ {policy.alpha_review}, otherwise PASS.")

st.sidebar.markdown("**Image**")
source = st.sidebar.radio("Source", ["Test sample", "Upload"], horizontal=True, key="source", label_visibility="collapsed")
image, image_name, mask_path, defect_type, sample_label = None, None, None, None, None
if source == "Test sample":
    try:
        samples = test_samples(category)
    except FileNotFoundError:
        samples = []
        st.sidebar.error("The test split is not available on this server. Upload an image instead.")
    if samples:
        types = ["any"] + sorted({s[2] for s in samples}, key=lambda t: (t != "good", t))
        dtype = st.sidebar.selectbox("Defect type", types, key="defect_type",
                                     format_func=lambda t: "Any (blind)" if t == "any" else ui.label(t))
        pool = [s for s in samples if dtype in ("any", s[2])]
        k = st.sidebar.selectbox("Sample", range(len(pool)), format_func=lambda i: f"Sample {i + 1:02d} of {len(pool)}",
                                 key="sample")
        st.sidebar.button("Random sample", width="stretch",
                          on_click=lambda n=len(pool): st.session_state.update(sample=random.randrange(n)))
        image_name, mask_path, defect_type = pool[k]
        sample_label = f"{ui.label(category)} · sample {k + 1:02d}" + ("" if dtype == "any" else f" ({ui.label(dtype)})")
        st.sidebar.caption("From the official test split, never used to fit a model or set a threshold.")
        try:
            image = Image.open(RAW / image_name)
            image.load()
        except FileNotFoundError:
            st.sidebar.error("Dataset images are not available on this server. Upload an image instead.")
            image = None
else:
    up = st.sidebar.file_uploader("Image file", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"], key="upload")
    st.sidebar.caption(f"The detector knows normal {ui.label(category).lower()} parts only; anything else scores "
                       "as unlike them.")
    if up is not None:
        try:
            image = Image.open(io.BytesIO(up.getvalue()))
            image.load()
            image_name = sample_label = up.name
        except (UnidentifiedImageError, OSError):
            st.sidebar.error("This file is not a readable image.")
            image = None

# --- Header and tabs ----------------------------------------------------------------------------------------
try:
    det, cold_ms = get_detector(method, category)
except FileNotFoundError:
    det, cold_ms = None, None
device = None if det is None else ("GPU" if det.device.type == "cuda" else "CPU")

st.title("Visual inspection")
st.caption(" · ".join(x for x in (ui.label(category), DETECTORS[method], f"{POLICIES.get(policy_name, policy_name)} policy",
                                  device and f"{device} inference") if x))
tab_inspect, tab_perf, tab_method = st.tabs(["Inspection", "Performance", "Methodology"])

with tab_perf:
    res = saved_results()
    st.markdown("**Detection on the official test split**")
    st.dataframe(ui.detection_rows(res, CATEGORIES, DETECTORS), hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.3f") for c in ("Image AUROC", "Pixel AUROC", "Pixel AP")})
    macro = res["benchmark"]["summary"]["macro"]
    pc, ae = (macro[m]["confirmatory"]["image_auroc"] for m in ("patchcore", "autoencoder"))
    st.caption(f"Bottle guided development (exploratory); metal nut and transistor are confirmatory. Macro image AUROC "
               f"on the confirmatory products: PatchCore-style {pc['value']:.3f} [{pc['ci95'][0]:.3f}, {pc['ci95'][1]:.3f}], "
               f"autoencoder {ae['value']:.3f} [{ae['ci95'][0]:.3f}, {ae['ci95'][1]:.3f}]. 95% bootstrap intervals.")

    st.markdown(f"**Decisions on the test split, {POLICIES.get(policy_name, policy_name).lower()} policy**")
    st.dataframe(ui.decision_rows(res, CATEGORIES, DETECTORS, policy_name), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="percent")
                                for c in ("Defect miss rate", "Review rate")})
    st.caption("Normals not passed = sent to review or rejected. Defects caught = sent to review or rejected. "
               "Thresholds come from held-out normal images only.")

    st.markdown(f"**Robustness to acquisition changes, {ui.label(category).lower()}**")
    bar = lambda: st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)  # noqa: E731
    st.dataframe(ui.robustness_rows(res, category, DETECTORS), hide_index=True, width="stretch", column_config={
        **{f"{k} AUROC": st.column_config.NumberColumn(format="%.3f") for k in ("PC", "AE")},
        **{f"{k} {s}": bar() for k in ("PC", "AE") for s in ("normals not passed", "defects missed")}})
    st.caption("PC = PatchCore-style, AE = autoencoder. Each test image perturbed; models and the balanced policy's "
               "thresholds kept fixed. Ranking (AUROC) survives most changes; fixed thresholds do not, so any change "
               "to the station needs recalibration.")

    st.markdown("**Latency per inspection**")
    st.dataframe(ui.latency_rows(res, DETECTORS), hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.1f")
        for c in ("Median (ms)", "95th pct (ms)", "Model (ms)", "Decode (ms)")})
    lat = res["latency"]
    st.caption(f"Warm latency, one image per call after 5 warm-up calls: PNG decode, resize, model and decision. "
               f"{lat['gpu']} GPU, {lat['cpu_threads']} CPU threads. The first call after loading a detector is slower "
               "(cold start: CUDA kernel initialization, about 0.4 s on this GPU); the app runs it at load time"
               + (f", where it took {cold_ms:.0f} ms for the current detector." if cold_ms is not None else "."))

with tab_method:
    st.markdown("""
**Task.** Detect defects on a product while training on normal parts only: defects are rare and varied, so the
detectors learn what *normal* looks like and score how far a new part departs from it. Images are resized to 256×256.

**Autoencoder (baseline).** A small convolutional network trained from scratch to compress and rebuild normal images.
The anomaly map is the smoothed reconstruction error: regions it cannot rebuild are unusual. Simple, but it also
rebuilds many defects well, so it misses them.

**PatchCore-style detector.** An ImageNet-pretrained ResNet describes every image patch. The descriptors of the normal
training patches are stored in a memory bank (subsampled to 10%). A new patch's anomaly score is the distance to its
nearest normal patch; no training is needed. The image score is the maximum of the map.

**Conformal calibration.** About 43 normal images per product are held out and never used for fitting. A new part's
p-value is its rank among their scores: (1 + number of held-out normals scoring at least as high) / (n + 1). The policy
turns it into a decision: REJECT if p ≤ α_reject, HUMAN REVIEW if p ≤ α_review, otherwise PASS. For normal parts like
the held-out ones, REJECT happens with probability at most α_reject and a non-PASS at most α_review. The guarantee
covers false alarms only, not missed defects, and holds only while the station (lighting, focus, alignment) is
unchanged.

**Reading the display.** The anomaly map uses one fixed scale per detector and product, from 0 to the REJECT
threshold, and is never stretched per image: a clean part stays dark. Red in the localization view marks pixels above
the review threshold. The p-value is a rank, not the probability that the part is defective.""")
    if det is not None:
        cal = det.calibration_scores
        st.caption(f"Current setup: {len(cal)} held-out normals; review threshold "
                   f"{score_threshold(cal, policy.alpha_review):.4g}, REJECT threshold "
                   f"{score_threshold(cal, policy.alpha_reject):.4g} (anomaly-score units). Smallest possible p-value "
                   f"1/(n + 1) = {1 / (len(cal) + 1):.3f}, so REJECT means above every held-out normal.")

with tab_inspect:
    if det is None:
        st.error("The model files for this detector are not available on this server.")
        st.stop()
    if method == "autoencoder":
        st.warning("Baseline for comparison only: with the balanced policy it passed 30–87% of the defective test parts.")
    if image is None:
        st.info("Choose a test sample or upload an image in the sidebar.")
        st.stop()
    if source == "Upload" and max(image.size) > 1.2 * min(image.size):
        st.warning(f"The image is {image.size[0]}×{image.size[1]}; it is resized to a square without cropping, "
                   "which distorts it.")

    key = (category, method, policy_name, image_name, image.size)
    if st.session_state.get("current", {}).get("key") != key:
        r = inspect(det, image, policy)
        r.update(key=key, id=uuid.uuid4().hex[:8], time=datetime.now().isoformat(timespec="seconds"))
        st.session_state["current"] = r
        st.session_state["reveal"] = False  # each new inspection starts blind
        row = {"id": r["id"], "time": r["time"], "category": category, "detector": method, "policy": policy_name,
               "image": image_name, "score": round(r["score"], 6), "p_value": round(r["p"], 4), "decision": r["decision"],
               "latency_ms": round(r["ms"]["total"], 1), "device": det.device.type}
        st.session_state.setdefault("history", []).append({
            "id": r["id"], "Time": r["time"][11:], "Image": sample_label, "Detector": DETECTORS[method],
            "Decision": r["decision"], "Score": round(r["score"], 4), "p-value": round(r["p"], 3),
            "Latency (ms)": round(r["ms"]["total"]), "Operator verdict": ""})
        append_csv("inspections.csv", INSPECTION_FIELDS, row)
    r = st.session_state["current"]

    cal = det.calibration_scores
    t_reject, t_review = score_threshold(cal, policy.alpha_reject), score_threshold(cal, policy.alpha_review)
    revealed = source == "Test sample" and st.session_state.get("reveal", False)
    truth = None
    if revealed and mask_path:
        with Image.open(RAW / mask_path) as m:
            truth = np.asarray(m.convert("L").resize((det.image_size,) * 2, Image.NEAREST)) > 127
    heat, overlay = ui.render(r["image"], r["map"], t_review, t_reject, truth)

    reason = {REJECT: f"Score above every held-out normal part (p ≤ {policy.alpha_reject})",
              REVIEW: f"Score among the highest normal parts ({policy.alpha_reject} < p ≤ {policy.alpha_review})",
              PASS: f"Score within the range of normal parts (p > {policy.alpha_review})"}[r["decision"]]
    d0, d1, d2, d3 = st.columns([2.4, 1, 1, 1], vertical_alignment="center")
    d0.markdown(f"<div style='background:{ui.COLORS[r['decision']]};color:#fff;padding:8px 16px;border-radius:4px'>"
                f"<div style='font-size:1.7rem;font-weight:700;letter-spacing:.02em;line-height:1.25'>{r['decision']}</div>"
                f"<div style='font-size:.85rem;opacity:.9'>{reason}</div></div>", unsafe_allow_html=True)
    d1.metric("Anomaly score", f"{r['score']:.3g}", help="Maximum of the anomaly map: a distance or reconstruction "
              "error, not a probability. The scale differs per detector and product.")
    d2.metric("p-value", f"{r['p']:.3f}", help="Rank of the score among the held-out normal parts. "
              "Not the probability that the part is defective.")
    d3.metric("Latency", f"{r['ms']['total']:.0f} ms",
              help=f"Warm {device} inference: preprocess {r['ms']['preprocess']:.1f} ms, model {r['ms']['model']:.1f} ms, "
                   f"decision {r['ms']['decision']:.2f} ms (file decoding excluded). The one-time cold start when this "
                   f"detector was loaded took {cold_ms:.0f} ms and is not included.")

    i0, i1, i2 = st.columns(3, gap="small")
    i0.image(r["image"], caption="Original", clamp=True, width="stretch")
    i1.image(overlay, clamp=True, width="stretch", caption="Defect localization: red above the review threshold"
             + (", green outline = annotated defect" if truth is not None else ""))
    with i2:
        st.image(heat, width="stretch", caption="Anomaly map, fixed scale (saturates at the REJECT threshold)")
        st.altair_chart(ui.colorbar(t_review, t_reject), width="stretch")

    c0, c1 = st.columns([3, 2], gap="large")
    with c0:
        st.markdown("**Score against the held-out normal parts**")
        st.altair_chart(ui.threshold_chart(cal, r["score"], t_review, t_reject, r["decision"]), width="stretch")
        n_ge = round(r["p"] * (len(cal) + 1)) - 1
        st.caption(f"Grey ticks: the {len(cal)} held-out normal parts; {n_ge} score at least as high as this one.")
    with c1:
        if source == "Test sample":
            if st.toggle("Reveal ground truth", key="reveal"):
                defective = defect_type != "good"
                text, color = ui.outcome(r["decision"], defective)
                st.markdown(f"Ground truth: **{'Defective, ' + ui.label(defect_type).lower() if defective else 'Normal'}**"
                            f"  \n:{color}[{text}]")
        with st.form("feedback", clear_on_submit=True, border=False):
            verdict = st.radio("Operator verdict", VERDICTS, index=None, horizontal=True, key="verdict")
            comment = st.text_input("Comment (optional)", key="comment")
            if st.form_submit_button("Record verdict", key="record_verdict"):
                if verdict is None:
                    st.error("Select a verdict before recording.")
                else:
                    append_csv("feedback.csv", FEEDBACK_FIELDS, {"id": r["id"], "time": datetime.now().isoformat(
                        timespec="seconds"), "operator_verdict": verdict, "comment": comment})
                    for h in st.session_state["history"]:
                        if h["id"] == r["id"]:
                            h["Operator verdict"] = verdict
                    st.success(f"Verdict recorded: {verdict.lower()}.")

    history = st.session_state.get("history", [])
    with st.expander(f"Session history ({len(history)})"):
        st.dataframe([{k: v for k, v in h.items() if k != "id"} for h in history[::-1]], hide_index=True, width="stretch")
