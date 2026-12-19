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


def test_replay_matches_every_saved_policy_and_manifest():
    from inspection.data import read_manifest
    from inspection.decision import Policy

    res = ui.load_results(REPO / "results")
    for category in ("bottle", "metal_nut", "transistor"):
        samples = [s for s in read_manifest(REPO / f"data/processed/splits/{category}.csv") if s.subset == "test"]
        for method in ("patchcore", "autoencoder"):
            run = res["benchmark"][f"{method}_{category}"]
            assert list(run["test_image_scores"]) == [s.image_path for s in samples]
            policies = res["calibration"]["results"][f"{method}/{category}"]["policies"]
            for saved in policies.values():
                counts = {k: dict.fromkeys(DECISIONS, 0) for k in ("normal", "defective")}
                for s in samples:
                    result = ui.replay(run, s.image_path, Policy(**saved["policy"]))
                    counts["defective" if s.label else "normal"][result["decision"]] += 1
                assert counts == saved["counts"]


def test_replay_is_blind_resets_and_never_logs(app, tmp_path, monkeypatch):
    monkeypatch.setenv("INSPECTION_RUN", "absent_test_run")
    at = app.run()
    assert not at.exception and not at.file_uploader
    assert decision_banner(at) == "REJECT"
    assert not at.toggle(key="reveal").value
    at.selectbox(key="category").set_value("transistor").run()
    assert decision_banner(at) == "HUMAN REVIEW"
    at.toggle(key="reveal").set_value(True).run()
    assert any("damaged case" in m.value for m in at.markdown)
    at.selectbox(key="sample").set_value(26).run()
    assert not at.toggle(key="reveal").value and decision_banner(at) == "PASS"
    at.selectbox(key="policy").set_value("cautious").run()
    assert decision_banner(at) == "HUMAN REVIEW"
    at.selectbox(key="policy").set_value("binary").run()
    assert decision_banner(at) == "PASS"
    at.selectbox(key="defect_type").set_value("bent_lead").run()
    assert not at.exception and at.selectbox(key="sample").value == 0
    assert not list(tmp_path.glob("*.csv")) and not at.get("form")


def test_binary_policy_has_no_review_legend_or_duplicate_tick():
    from inspection.decision import Policy

    assert "Review" not in ui.policy_text(Policy(0.025, 0.025))
    spec = ui.threshold_chart([1, 2, 3], 2.5, 3, 3, "PASS").to_dict()
    assert spec["layer"][0]["encoding"]["color"]["scale"]["domain"] == ["PASS", "REJECT"]
    assert ui.colorbar(3, 3).to_dict()["encoding"]["x"]["axis"]["values"] == [0, 3]


def test_outline_does_not_wrap_at_image_boundaries():
    ring = ui.outline(np.ones((6, 6), bool), width=1)
    assert ring.sum() == 20 and ring[0].all() and ring[-1].all()


def test_same_name_and_size_upload_recomputes(app, tmp_path, monkeypatch):
    """Use a temporary tiny CPU detector and two different images of the same dimensions."""
    import torch

    from inspection.models.autoencoder import ConvAutoencoder

    # Unique run avoids reusing cached models from other tests.
    run = "fixture_" + tmp_path.name
    monkeypatch.setenv("INSPECTION_RUN", run)
    root = tmp_path / "project"
    for folder in ("app", "artifacts/" + run, "results/" + run):
        (root / folder).mkdir(parents=True)
    (root / "app/streamlit_app.py").write_text(APP.read_text())
    for name in ("configs", "src"):
        (root / name).symlink_to(REPO / name, target_is_directory=True)
    for name in ("benchmark_v1", "robustness_v1", "calibration_v1", "latency_v1.json"):
        (root / "results" / name).symlink_to(REPO / "results" / name)
    net = ConvAutoencoder((2,), 1)
    for parameter in net.parameters():
        parameter.data.zero_()
    config = {"score": {"blur_sigma": 0.0}, "model": {"channels": [2], "latent_channels": 1}, "image_size": 32}
    torch.save({"config": config, "state_dict": net.state_dict()}, root / f"artifacts/{run}/autoencoder_bottle.pt")
    (root / f"results/{run}/autoencoder_bottle.json").write_text(json.dumps({"calibration_image_scores": [
        i / 1000 for i in range(1, 43)]}))
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(root / "app/streamlit_app.py"), default_timeout=60).run()
    at.selectbox(key="detector").set_value("autoencoder").run()
    for color, expected in [(128, "PASS"), (255, "REJECT")]:
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (color,) * 3).save(buf, "PNG")
        at.file_uploader(key="upload").set_value(("part.png", buf.getvalue(), "image/png")).run()
        assert not at.exception
        assert decision_banner(at) == expected
    assert len((tmp_path / "inspections.csv").read_text().splitlines()) == 3


def test_offline_export_matches_the_benchmark(tmp_path):
    import subprocess

    target = tmp_path / "demo.html"
    subprocess.run([sys.executable, str(REPO / "scripts/build_demo.py"), str(target)], check=True)
    html = target.read_text()
    data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
    assert len(data["examples"]) == 12 and len(data["figures"]) == 2
    assert all(v.startswith("iVBOR") for v in data["figures"].values())
    assert data["examples"][0]["path"] == "metal_nut/test/bent/002.png"
    missed = data["examples"][11]
    assert missed["path"] == "transistor/test/misplaced/000.png"
    assert missed["patchcore"]["decision"] == {"balanced": "PASS", "cautious": "HUMAN REVIEW", "binary": "PASS"}
