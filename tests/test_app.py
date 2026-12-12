"""Tests of the Streamlit app: display helpers (unit) and the app itself, run headless with streamlit's AppTest
(integration, needs the benchmark_v1 artifacts and the MVTec data)."""

from __future__ import annotations

import csv
import io
import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "app" / "streamlit_app.py"
sys.path.insert(0, str(APP.parent))
import ui  # noqa: E402

needs_artifacts = pytest.mark.skipif(
    not (REPO / "artifacts" / "benchmark_v1" / "patchcore_bottle.pt").exists()
    or not (REPO / "data" / "raw" / "mvtec_ad" / "bottle").exists(),
    reason="benchmark_v1 artifacts or MVTec data absent")
DECISIONS = ("PASS", "HUMAN REVIEW", "REJECT")


# --- Display helpers ------------------------------------------------------------------------------------------

def test_heatmap_uses_a_fixed_scale_not_per_image_normalization() -> None:
    img = np.full((8, 8, 3), 0.5)
    low = np.full((8, 8), 0.1)
    low[0, 0] = 0.2  # a per-image min-max stretch would paint this pixel at the top of the colormap
    heat, overlay = ui.render(img, low, t_review=0.8, t_reject=1.0)
    cmap = matplotlib.colormaps[ui.CMAP]
    assert np.allclose(heat[1, 1], cmap(0.1)[:3]) and np.allclose(heat[0, 0], cmap(0.2)[:3])
    assert np.allclose(overlay, img)  # nothing above the review threshold: no red
    heat, overlay = ui.render(img, np.full((8, 8), 5.0), 0.8, 1.0)
    assert np.allclose(heat, cmap(1.0)[:3])  # saturates at the REJECT threshold
    assert (overlay[..., 0] > img[..., 0]).all()


def test_ground_truth_outline() -> None:
    mask = np.zeros((10, 10), bool)
    mask[2:8, 2:8] = True
    ring = ui.outline(mask, width=1)
    assert ring[2, 2] and ring[7, 5] and not ring[4, 4] and not ring[0, 0]
    _, overlay = ui.render(np.zeros((10, 10, 3)), np.zeros((10, 10)), 0.5, 1.0, truth=mask)
    assert np.allclose(overlay[2, 2], ui.TRUTH_RGB) and np.allclose(overlay[4, 4], 0)


def test_display_labels() -> None:
    assert ui.label("metal_nut") == "Metal nut" and ui.label("good") == "Normal"
    assert ui.condition_label(["blur", 2.0]) == "Blur σ = 2 px" and ui.condition_label(None) == "Clean (reference)"
    assert ui.outcome("PASS", defective=True) == ("Defect missed", "red")


def test_threshold_chart_and_colorbar_build() -> None:
    assert ui.threshold_chart([1.0, 1.2, 1.4], 2.0, 1.3, 1.45, "REJECT").to_dict()["layer"]
    assert ui.colorbar(1.3, 1.45).to_dict()["encoding"]["x"]["axis"]["values"] == [0, 1.3, 1.45]


def test_performance_tables_read_saved_results_unchanged() -> None:
    res = ui.load_results(REPO / "results")
    dets = {"patchcore": "PC", "autoencoder": "AE"}
    rows = ui.detection_rows(res, ["metal_nut"], dets)
    saved = json.loads((REPO / "results/benchmark_v1/patchcore_metal_nut.json").read_text())["test_metrics"]
    assert rows[0]["Image AUROC"] == saved["image_auroc"] and rows[0]["Set"] == "confirmatory"
    dec = ui.decision_rows(res, ["transistor"], dets, "balanced")[0]
    assert dec["Defects caught"] == "36/40" and dec["Normals rejected"] == "4/60"  # docs/technical_report.md, E3
    assert len(ui.robustness_rows(res, "bottle", dets)) == 13  # clean + 12 perturbations
    assert {r["Device"] for r in ui.latency_rows(res, dets)} <= {"GPU", "CPU"}


# --- App ------------------------------------------------------------------------------------------------------

@pytest.fixture
def app(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("INSPECTION_APP_DATA", str(tmp_path))  # keep test runs out of app/data
    return AppTest.from_file(str(APP), default_timeout=180)


def decision_banner(at) -> str:
    banners = [m.value for m in at.markdown if "border-radius" in m.value]
    assert len(banners) == 1
    return next(d for d in DECISIONS if f">{d}<" in banners[0])


@needs_artifacts
@pytest.mark.parametrize("method", ["patchcore", "autoencoder"])
def test_inspects_a_test_sample_and_requires_an_explicit_verdict(app, tmp_path, method) -> None:
    at = app.run()
    assert not at.exception
    at.selectbox(key="detector").set_value(method).run()
    at.selectbox(key="defect_type").set_value("broken_large").run()
    assert not at.exception, at.exception
    decision_banner(at)
    rows = list(csv.DictReader((tmp_path / "inspections.csv").open()))
    assert rows[-1]["detector"] == method and 0 < float(rows[-1]["p_value"]) <= 1

    at.button(key="record_verdict").click().run()  # submit with no verdict selected
    assert at.error and not (tmp_path / "feedback.csv").exists()
    at.radio(key="verdict").set_value("Part is defective")
    at.button(key="record_verdict").click().run()
    assert not at.exception
    fb = list(csv.DictReader((tmp_path / "feedback.csv").open()))
    assert fb[-1]["id"] == rows[-1]["id"] and fb[-1]["operator_verdict"] == "Part is defective"


@needs_artifacts
def test_ground_truth_is_hidden_until_revealed_and_resets_per_sample(app) -> None:
    at = app.run()
    at.selectbox(key="defect_type").set_value("broken_large").run()
    assert not any("Ground truth" in m.value for m in at.markdown)
    at.toggle(key="reveal").set_value(True).run()
    assert any("Ground truth: **Defective, broken large**" in m.value for m in at.markdown)
    at.selectbox(key="sample").set_value(1).run()
    assert not at.toggle(key="reveal").value


@needs_artifacts
def test_tabs_show_readable_labels_and_no_paths(app) -> None:
    at = app.run()
    assert [t.label for t in at.tabs] == ["Inspection", "Performance", "Methodology"]
    assert len(at.dataframe) == 5  # 4 performance tables + session history
    text = " ".join(e.value for kind in ("markdown", "caption", "metric", "warning", "info", "error")
                    for e in getattr(at, kind) if isinstance(e.value, str))
    assert str(REPO) not in text and "/test/" not in text
    assert not re.search(r"\b(metal_nut|broken_large|benchmark_v1|calibration_v1)\b", text)


@needs_artifacts
def test_upload(app) -> None:
    at = app.run()
    at.radio(key="source").set_value("Upload").run()
    assert at.info  # nothing uploaded yet
    buf = io.BytesIO()
    Image.open(REPO / "data/raw/mvtec_ad/bottle/test/good/000.png").save(buf, format="PNG")
    at.file_uploader(key="upload").set_value(("part.png", buf.getvalue(), "image/png")).run()
    assert not at.exception, at.exception
    decision_banner(at)
    assert not any(t.label == "Reveal ground truth" for t in at.toggle)
    at.file_uploader(key="upload").set_value(("bad.png", b"not an image", "image/png")).run()
    assert not at.exception and any("not a readable image" in e.value for e in at.sidebar.error)
