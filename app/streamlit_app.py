"""Industrial inspection demo: anomaly map, conformal p-value and PASS / HUMAN REVIEW / REJECT.

Run from the repository root:
    source scripts/env.sh && .venv/bin/streamlit run app/streamlit_app.py

Needs the benchmark_v1 artifacts (artifacts/benchmark_v1/) and results (results/benchmark_v1/, committed).
Inspections and operator feedback are appended to two CSV files in app/data/ (git-ignored; override the folder
with INSPECTION_APP_DATA).
"""

from __future__ import annotations

import csv
import io
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import yaml
from PIL import Image, UnidentifiedImageError

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from inspection.data import read_manifest  # noqa: E402
from inspection.decision import PASS, REJECT, REVIEW, Policy, score_threshold  # noqa: E402
from inspection.inference import inspect, load_detector  # noqa: E402

BASE = yaml.safe_load((REPO / "configs" / "default.yaml").read_text())
DECISION_CFG = yaml.safe_load((REPO / "configs" / "decision.yaml").read_text())
RAW = REPO / BASE["paths"]["raw_data"]
DATA_DIR = Path(os.environ.get("INSPECTION_APP_DATA", REPO / "app" / "data"))
DETECTORS = {"patchcore": "PatchCore-style (recommended)", "autoencoder": "Autoencoder (baseline, comparison only)"}
COLORS = {PASS: "#2e7d32", REVIEW: "#f9a825", REJECT: "#c62828"}
INSPECTION_FIELDS = ["id", "time", "category", "detector", "policy", "image", "score", "p_value", "decision",
                     "latency_ms", "device"]
FEEDBACK_FIELDS = ["id", "time", "operator_verdict", "comment"]


@st.cache_resource(show_spinner="Loading detector...")
def get_detector(method: str, category: str):
    return load_detector(method, category, "benchmark_v1")


@st.cache_data
def test_examples(category: str) -> dict[str, list[tuple[str, str | None]]]:
    """Test images by defect type: ``{type: [(image_path, mask_path), ...]}``."""
    out: dict[str, list] = {}
    for s in read_manifest(REPO / BASE["paths"]["splits"] / f"{category}.csv"):
        if s.subset == "test":
            out.setdefault(s.defect_type, []).append((s.image_path, s.mask_path))
    return out


def append_csv(name: str, fields: list[str], row: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / name
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)


def render(img: np.ndarray, amap: np.ndarray, t_review: float, t_reject: float) -> tuple[np.ndarray, np.ndarray]:
    """Heatmap on a fixed scale [0, REJECT threshold], and an overlay that is red only above the review threshold."""
    heat = matplotlib.colormaps["inferno"](np.clip(amap / t_reject, 0, 1))[..., :3]
    span = t_reject - t_review
    a = np.clip((amap - t_review) / span, 0, 1) if span > 0 else (amap > t_reject).astype(float)
    a = (0.25 + 0.5 * a) * (amap > t_review)  # visible as soon as a pixel crosses the review threshold
    overlay = img * (1 - a[..., None]) + np.array([1.0, 0.0, 0.0]) * a[..., None]
    return heat, overlay


# --- Sidebar: inputs ---------------------------------------------------------------------------------------
st.set_page_config(page_title="Industrial inspection", layout="wide")
st.sidebar.title("Inspection station")
category = st.sidebar.selectbox("Product category", BASE["dataset"]["categories"], key="category")
method = st.sidebar.selectbox("Detector", list(DETECTORS), format_func=DETECTORS.get, key="detector")
policy_name = st.sidebar.selectbox("Decision policy", list(DECISION_CFG["policies"]),
                                   index=list(DECISION_CFG["policies"]).index(DECISION_CFG["default_policy"]))
policy = Policy(**DECISION_CFG["policies"][policy_name])
st.sidebar.caption(f"REJECT if p ≤ {policy.alpha_reject}, HUMAN REVIEW if p ≤ {policy.alpha_review}, else PASS.")
source = st.sidebar.radio("Image source", ["Dataset example", "Upload"], horizontal=True)

image, image_name, mask_path = None, None, None
if source == "Dataset example":
    try:
        ex = test_examples(category)
    except FileNotFoundError as e:
        st.sidebar.error(f"Split manifest not found: {e}")
        ex = {}
    if ex:
        dtype = st.sidebar.selectbox("Defect type (ground truth)", sorted(ex, key=lambda t: (t != "good", t)), key="defect_type")
        files = ex[dtype]
        k = st.sidebar.selectbox("Image", range(len(files)), format_func=lambda i: Path(files[i][0]).name)
        image_name, mask_path = files[k]
        st.sidebar.caption("Examples come from the official test split, which was never used to fit a model or set a threshold.")
        try:
            image = Image.open(RAW / image_name)
            image.load()
        except FileNotFoundError:
            st.sidebar.error(f"Image not found under {RAW}. Download the data with scripts/prepare_data.py.")
            image = None
else:
    up = st.sidebar.file_uploader("Image file", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
    if up is not None:
        try:
            image = Image.open(io.BytesIO(up.getvalue()))
            image.load()
            image_name = up.name
        except (UnidentifiedImageError, OSError):
            st.sidebar.error("This file is not a readable image.")
            image = None

# --- Main panel ---------------------------------------------------------------------------------------------
st.title("Visual inspection")
st.caption(f"{category} · {DETECTORS[method]} · policy `{policy_name}`")

try:
    det = get_detector(method, category)
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

if method == "autoencoder":
    st.warning("The autoencoder is a from-scratch baseline. With the `balanced` policy it passed 30-87% of the "
               "defective test parts (results/calibration_v1). Use it for comparison, not for decisions.")
if image is None:
    st.info("Choose a dataset example or upload an image in the sidebar.")
    st.stop()
if source == "Upload":
    w, h = image.size
    if max(w, h) > 1.2 * min(w, h):
        st.warning(f"The image is {w}×{h}; it is resized to a square without cropping, which distorts it.")
    st.caption("The detector is fitted on one product category. An image of anything else simply scores as unlike "
               "the normal parts it knows.")

key = (category, method, policy_name, image_name, image.size)
rerun = st.button("Inspect again")
if rerun or st.session_state.get("current", {}).get("key") != key:
    r = inspect(det, image, policy)
    r.update(key=key, id=uuid.uuid4().hex[:8], time=datetime.now().isoformat(timespec="seconds"))
    st.session_state["current"] = r
    row = {"id": r["id"], "time": r["time"], "category": category, "detector": method, "policy": policy_name,
           "image": image_name, "score": round(r["score"], 6), "p_value": round(r["p"], 4), "decision": r["decision"],
           "latency_ms": round(r["ms"]["total"], 1), "device": det.device.type}
    st.session_state.setdefault("history", []).append({**row, "feedback": ""})
    append_csv("inspections.csv", INSPECTION_FIELDS, row)
r = st.session_state["current"]

cal = det.calibration_scores
t_reject, t_review = score_threshold(cal, policy.alpha_reject), score_threshold(cal, policy.alpha_review)
heat, overlay = render(r["image"], r["map"], t_review, t_reject)

left, right = st.columns([3, 2])
with left:
    c1, c2, c3 = st.columns(3)
    c1.image(r["image"], caption="Input (256×256)", clamp=True, width="stretch")
    c2.image(heat, caption=f"Anomaly map (0 to the REJECT threshold {t_reject:.4g})", width="stretch")
    c3.image(overlay, caption="Red: local score above the review threshold", clamp=True, width="stretch")
    if source == "Dataset example":
        truth = "normal" if mask_path is None else f"defective ({Path(image_name).parts[2]})"
        st.caption(f"Ground truth (dataset label, not used by the system): **{truth}**")
with right:
    st.markdown(f"<div style='background:{COLORS[r['decision']]};color:white;padding:14px;border-radius:6px;"
                f"font-size:28px;font-weight:600;text-align:center'>{r['decision']}</div>", unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    m1.metric("Anomaly score", f"{r['score']:.4g}", help="Maximum of the anomaly map. A distance or an error, not a probability.")
    m2.metric("Conformal p-value", f"{r['p']:.3f}",
              help="(1 + number of calibration normals scoring at least as high) / (n + 1). Not the probability of a defect.")
    m3, m4 = st.columns(2)
    m3.metric("Score / REJECT threshold", f"{r['score'] / t_reject:.2f}")
    m4.metric("Latency (ms)", f"{r['ms']['total']:.0f}",
              help=f"preprocess {r['ms']['preprocess']:.1f}, model {r['ms']['model']:.1f}, decision {r['ms']['decision']:.2f} ms "
                   "(image decoding excluded). The first call after loading includes GPU warm-up.")
    n_ge = round(r["p"] * (len(cal) + 1)) - 1
    st.caption(f"{n_ge} of {len(cal)} held-out normal calibration images score at least this high. For a normal part "
               f"like those, P(REJECT) ≤ {policy.alpha_reject} and P(not PASS) ≤ {policy.alpha_review}, averaged over "
               "calibration sets. These rates say nothing about missed defects.")

    with st.form("feedback", clear_on_submit=True):
        verdict = st.radio("Operator verdict", ["Decision correct", "Part is defective", "Part is normal"], horizontal=True,
                           key="verdict")
        comment = st.text_input("Comment (optional)")
        if st.form_submit_button("Record feedback"):
            append_csv("feedback.csv", FEEDBACK_FIELDS, {"id": r["id"], "time": datetime.now().isoformat(timespec="seconds"),
                                                         "operator_verdict": verdict, "comment": comment})
            for h in st.session_state["history"]:
                if h["id"] == r["id"]:
                    h["feedback"] = verdict
            st.success(f"Feedback recorded for inspection {r['id']}.")

with st.expander("What the numbers mean"):
    st.markdown(f"""
- **Anomaly score**: the maximum of the anomaly map (PatchCore: distance of the most unusual patch to its nearest
  normal patch; autoencoder: squared reconstruction error). Larger means more unusual; the scale differs per detector
  and category.
- **Conformal p-value**: the score's rank among the {len(cal)} calibration images, normal parts never used for fitting.
  A small p-value means few normal parts score this high. It is **not** a probability that this part is defective.
- **Thresholds** (this policy): HUMAN REVIEW above {t_review:.4g}, REJECT above {t_reject:.4g}. With about 43
  calibration images the smallest possible p-value is about 0.023, so REJECT means "above every calibration normal".
- **Assumption**: the guarantee holds only if new normal parts look like the calibration parts (same station, lighting,
  focus). `06_robustness.ipynb` shows that blur, noise or brightness changes break it, so changes to the station
  require recalibration.""")

st.subheader("Inspection history (this session)")
st.dataframe(st.session_state.get("history", [])[::-1], width="stretch", hide_index=True)
st.caption(f"All inspections and feedback are appended to {DATA_DIR}/inspections.csv and feedback.csv.")
