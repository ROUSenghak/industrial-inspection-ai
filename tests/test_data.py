"""Tests for MVTec AD indexing, the fit/calibration split and the dataset.

Most tests build a tiny synthetic category in a temp folder, so they run
without the real data. Tests marked with ``REAL`` check the committed bottle
manifest against the extracted dataset and are skipped if it is absent.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from inspection.data import (
    MVTecDataset,
    build_manifest,
    check_manifest,
    index_category,
    load_subset,
    read_manifest,
    split_fit_calibration,
    write_manifest,
)

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw" / "mvtec_ad"
REAL = pytest.mark.skipif(not (RAW / "bottle").is_dir(), reason="bottle data not downloaded")


def _png(path: Path, size: int = 32, mode: str = "RGB", value: int = 128) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    shape = (size, size, 3) if mode == "RGB" else (size, size)
    Image.fromarray(np.full(shape, value, dtype=np.uint8), mode).save(path)


@pytest.fixture
def fake_root(tmp_path: Path) -> Path:
    """A miniature category: 10 train/good, 2 test/good, 3 test/crack with masks."""
    cat = tmp_path / "widget"
    for i in range(10):
        _png(cat / "train" / "good" / f"{i:03d}.png")
    for i in range(2):
        _png(cat / "test" / "good" / f"{i:03d}.png")
    for i in range(3):
        _png(cat / "test" / "crack" / f"{i:03d}.png")
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[8:16, 8:16] = 255  # a quarter-by-quarter square defect
        Image.fromarray(mask, "L").save(_mk(cat / "ground_truth" / "crack" / f"{i:03d}_mask.png"))
    return tmp_path


def _mk(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def test_index_category_counts_and_masks(fake_root: Path) -> None:
    train, test = index_category(fake_root, "widget")
    assert len(train) == 10 and all(s.label == 0 for s in train)
    assert sum(s.label == 1 for s in test) == 3
    assert all((s.mask_path is not None) == (s.label == 1) for s in test)


def test_missing_mask_is_an_error(fake_root: Path) -> None:
    (fake_root / "widget" / "ground_truth" / "crack" / "001_mask.png").unlink()
    with pytest.raises(FileNotFoundError):
        index_category(fake_root, "widget")


def test_split_is_deterministic_disjoint_and_sized(fake_root: Path) -> None:
    train, _ = index_category(fake_root, "widget")
    a = split_fit_calibration(train, 0.2, seed=42)
    b = split_fit_calibration(list(reversed(train)), 0.2, seed=42)  # input order must not matter
    assert a == b
    cal = {s.image_path for s in a if s.subset == "calibration"}
    fit = {s.image_path for s in a if s.subset == "fit"}
    assert len(cal) == 2 and len(fit) == 8 and not cal & fit
    assert cal | fit == {s.image_path for s in train}


def test_split_changes_with_seed(fake_root: Path) -> None:
    train, _ = index_category(fake_root, "widget")
    cal = lambda seed: {s.image_path for s in split_fit_calibration(train, 0.3, seed) if s.subset == "calibration"}  # noqa: E731
    assert len({frozenset(cal(seed)) for seed in range(5)}) > 1


def test_manifest_roundtrip(fake_root: Path, tmp_path: Path) -> None:
    samples = build_manifest(fake_root, "widget", 0.2, seed=0)
    write_manifest(samples, tmp_path / "m.csv")
    assert read_manifest(tmp_path / "m.csv") == samples


def test_check_manifest_rejects_test_image_in_fit(fake_root: Path) -> None:
    samples = build_manifest(fake_root, "widget", 0.2, seed=0)
    leaked = [replace(s, subset="fit") if s.subset == "test" and s.label == 0 else s for s in samples]
    with pytest.raises(ValueError, match="Leakage"):
        check_manifest(leaked)


def test_check_manifest_rejects_duplicates(fake_root: Path) -> None:
    samples = build_manifest(fake_root, "widget", 0.2, seed=0)
    with pytest.raises(ValueError, match="Duplicate"):
        check_manifest(samples + samples[:1])


def test_dataset_shapes_ranges_and_masks(fake_root: Path) -> None:
    samples = build_manifest(fake_root, "widget", 0.2, seed=0)
    ds = MVTecDataset(fake_root, samples, "test", image_size=16)
    assert len(ds) == 5
    for item in (ds[i] for i in range(len(ds))):
        assert item["image"].shape == (3, 16, 16) and item["mask"].shape == (1, 16, 16)
        assert 0.0 <= item["image"].min() and item["image"].max() <= 1.0
        assert set(item["mask"].unique().tolist()) <= {0.0, 1.0}  # nearest resize keeps it binary
        if item["label"] == 1:
            assert item["mask"].mean().item() == pytest.approx(1 / 16)  # 8x8 of 32x32 survives resizing
        else:
            assert item["mask"].sum() == 0


def test_dataset_normalization(fake_root: Path) -> None:
    samples = build_manifest(fake_root, "widget", 0.2, seed=0)
    ds = MVTecDataset(fake_root, samples, "fit", image_size=8, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    expected = (128 / 255 - 0.5) / 0.5
    assert torch.allclose(ds[0]["image"], torch.full((3, 8, 8), expected), atol=1e-5)


def test_load_subset_matches_dataset_order(fake_root: Path) -> None:
    samples = build_manifest(fake_root, "widget", 0.2, seed=0)
    out = load_subset(fake_root, samples, "test", image_size=16)
    ds = MVTecDataset(fake_root, samples, "test", image_size=16)
    assert out["image"].shape == (5, 3, 16, 16) and out["mask"].shape == (5, 1, 16, 16)
    assert out["image_path"] == [ds[i]["image_path"] for i in range(len(ds))]
    assert out["label"].tolist() == [ds[i]["label"] for i in range(len(ds))]


@REAL
def test_real_bottle_manifest_matches_data_and_protocol() -> None:
    import yaml

    cfg = yaml.safe_load((REPO / "configs" / "default.yaml").read_text())
    committed = read_manifest(REPO / cfg["paths"]["splits"] / "bottle.csv")  # also runs check_manifest
    regenerated = build_manifest(RAW, "bottle", cfg["dataset"]["calibration_fraction"], cfg["seed"])
    assert committed == regenerated
    subsets = [s.subset for s in committed]
    assert (subsets.count("fit"), subsets.count("calibration"), subsets.count("test")) == (167, 42, 83)
    assert sum(s.label for s in committed) == 63


@REAL
def test_real_bottle_item() -> None:
    samples = read_manifest(REPO / "data" / "processed" / "splits" / "bottle.csv")
    item = MVTecDataset(RAW, samples, "test", image_size=256)[0]
    assert item["image"].shape == (3, 256, 256) and item["mask"].shape == (1, 256, 256)
