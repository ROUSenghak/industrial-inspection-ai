"""Tests for detector loading, preprocessing and the robustness perturbations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from inspection.data import MVTecDataset, Sample
from inspection.evaluation.robustness import perturb
from inspection.inference import load_detector, preprocess

REPO = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO / "artifacts" / "benchmark_v1"


def test_preprocess_matches_dataset_and_accepts_any_mode(tmp_path) -> None:
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, (300, 300, 3), dtype=np.uint8))
    (tmp_path / "cat" / "train").mkdir(parents=True)
    img.save(tmp_path / "cat" / "train" / "a.png")
    ds = MVTecDataset(tmp_path, [Sample("cat/train/a.png", "fit", 0, "good", None)], "fit", 256)
    assert torch.equal(preprocess(img), ds[0]["image"])  # app inputs = training inputs
    for mode in ("L", "RGBA", "P"):
        x = preprocess(img.convert(mode), 128)
        assert x.shape == (3, 128, 128) and 0 <= x.min() and x.max() <= 1


def test_missing_artifact_gives_an_actionable_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="train_patchcore.py --category bottle"):
        load_detector("patchcore", "bottle", repo=tmp_path)
    with pytest.raises(ValueError):
        load_detector("padim", "bottle", repo=tmp_path)


@pytest.mark.skipif(not (ARTIFACTS / "autoencoder_bottle.pt").exists(), reason="benchmark_v1 artifacts absent")
@pytest.mark.parametrize("method", ["autoencoder", "patchcore"])
def test_loaded_detector_reproduces_benchmark_scores(method) -> None:
    """Pipeline check: real test images through load_detector give the scores the benchmark saved."""
    res = json.loads((REPO / "results" / "benchmark_v1" / f"{method}_bottle.json").read_text())
    paths = list(res["test_image_scores"])[:4]
    root = REPO / "data" / "raw" / "mvtec_ad"
    if not (root / paths[0]).exists():
        pytest.skip("MVTec data absent")
    det = load_detector(method, "bottle")
    assert len(det.calibration_scores) == res["n"]["calibration"]
    x = torch.stack([preprocess(Image.open(root / p)) for p in paths])
    maps, scores = det.score(x)
    assert maps.shape == (4, 1, 256, 256) and maps.device.type == "cpu"
    assert np.allclose(scores.numpy(), [res["test_image_scores"][p] for p in paths], rtol=1e-4)
    with pytest.raises(ValueError):
        det.anomaly_map(torch.zeros(1, 3, 128, 128))  # wrong input size


def test_perturbations_keep_shapes_ranges_and_mask_alignment() -> None:
    x, m = torch.zeros(2, 3, 64, 64), torch.zeros(2, 1, 64, 64)
    x[..., 20:30, 20:30], m[..., 20:30, 20:30] = 0.8, 1.0
    for kind, level in [("brightness", 1.2), ("contrast", 0.8), ("blur", 2.0), ("noise", 0.05), ("rotate", 5.0), ("shift", 4)]:
        xi, mi = perturb(x, m, kind, level)
        assert xi.shape == x.shape and mi.shape == m.shape
        assert 0 <= xi.min() and xi.max() <= 1 and set(mi.unique().tolist()) <= {0.0, 1.0}
    xi, mi = perturb(x, m, "shift", 4)  # image and mask move together, 4 px right and down
    assert torch.allclose(xi[..., 24:34, 24:34], torch.full((2, 3, 10, 10), 0.8)) and mi[..., 24:34, 24:34].all()
    xi, mi = perturb(x, m, "rotate", 5.0)
    assert ((xi[:, :1] > 0.4) == (mi > 0.5)).float().mean() > 0.99  # rotated square still under its rotated mask
    assert torch.equal(perturb(x, m, "noise", 0.05, seed=3)[0], perturb(x, m, "noise", 0.05, seed=3)[0])
    assert torch.equal(perturb(x, m, "brightness", 1.0)[0], x)  # identity level
    with pytest.raises(ValueError):
        perturb(x, m, "fog", 1.0)
