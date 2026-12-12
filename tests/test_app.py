"""Integration tests of the Streamlit app, run headless with streamlit's AppTest (needs the benchmark_v1 artifacts)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "app" / "streamlit_app.py"
needs_artifacts = pytest.mark.skipif(
    not (REPO / "artifacts" / "benchmark_v1" / "patchcore_bottle.pt").exists()
    or not (REPO / "data" / "raw" / "mvtec_ad" / "bottle").exists(),
    reason="benchmark_v1 artifacts or MVTec data absent")


@pytest.fixture
def app(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("INSPECTION_APP_DATA", str(tmp_path))  # keep test runs out of app/data
    return AppTest.from_file(str(APP), default_timeout=180)


@needs_artifacts
@pytest.mark.parametrize("method", ["patchcore", "autoencoder"])
def test_inspects_a_dataset_example_and_records_feedback(app, tmp_path, method) -> None:
    at = app.run()
    assert not at.exception
    at.selectbox(key="detector").set_value(method).run()
    at.selectbox(key="defect_type").set_value("broken_large").run()
    assert not at.exception, at.exception
    decision = [m.value for m in at.markdown if "border-radius" in m.value]
    assert decision and any(d in decision[0] for d in ("PASS", "HUMAN REVIEW", "REJECT"))
    assert len(at.dataframe) == 1
    rows = list(csv.DictReader((tmp_path / "inspections.csv").open()))
    assert rows[-1]["detector"] == method and 0 < float(rows[-1]["p_value"]) <= 1

    at.radio(key="verdict").set_value("Part is defective")
    at.button[-1].click().run()  # form submit
    assert not at.exception
    fb = list(csv.DictReader((tmp_path / "feedback.csv").open()))
    assert fb[-1]["id"] == rows[-1]["id"] and fb[-1]["operator_verdict"] == "Part is defective"
