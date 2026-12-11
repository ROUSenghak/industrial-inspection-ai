"""Tests for the PatchCore-style detector and the shared evaluation helpers."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from inspection.evaluation.metrics import bootstrap_indices, evaluate
from inspection.models.patchcore import FeatureExtractor, PatchCore, greedy_coreset, nn_distance


def test_greedy_coreset_covers_every_cluster() -> None:
    g = torch.Generator().manual_seed(0)
    centres = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    x = torch.cat([c + 0.1 * torch.randn(50, 2, generator=g) for c in centres])
    sel = greedy_coreset(x, 3, proj_dim=None, seed=0)
    assert sorted((sel // 50).tolist()) == [0, 1, 2]  # one point from each cluster
    assert len(set(sel.tolist())) == 3
    assert torch.equal(greedy_coreset(x, 500), torch.arange(150))  # n >= len keeps everything


def test_nn_distance_matches_brute_force() -> None:
    g = torch.Generator().manual_seed(1)
    q, bank = torch.randn(37, 8, generator=g), torch.randn(11, 8, generator=g)
    brute = ((q[:, None] - bank[None]) ** 2).sum(-1).sqrt().min(1).values
    assert torch.allclose(nn_distance(q, bank, chunk=5), brute, atol=1e-5)


def test_patchcore_shapes_and_zero_score_on_memorized_image() -> None:
    torch.manual_seed(0)
    ext = FeatureExtractor(weights=None)  # random weights: tests the plumbing, not the features
    ext.train()  # must stay frozen
    assert not ext.training
    x = torch.randn(2, 3, 64, 64)
    assert ext(x).shape == (2, 1536, 8, 8)

    model = PatchCore(ext, coreset_ratio=1.0, blur_sigma=0.0).fit(x[:1])
    assert model.bank.shape == (64, 1536)
    maps = model.anomaly_map(x)
    assert maps.shape == (2, 1, 64, 64)
    # every patch of a fitted image is in the bank: zero up to float32 cdist error
    assert maps[0].max() < 0.01 * maps[1].max()


def test_evaluate_and_bootstrap() -> None:
    y = np.array([0, 0, 1, 1, 1])
    masks = np.zeros((5, 1, 4, 4))
    masks[2:, :, :2] = 1
    m = evaluate([0.1, 0.2, 0.9, 0.8, 0.7], y, masks + 0.01, masks, ["good", "good", "a", "a", "b"])
    assert m["image_auroc"] == 1.0 and m["pixel_auroc"] == 1.0
    assert m["image_auroc_per_defect"] == {"a": 1.0, "b": 1.0}

    idx = bootstrap_indices(y, n_boot=100, seed=0)
    assert idx.shape == (100, 5)
    assert (y[idx].sum(1) == 3).all()  # class counts fixed in every resample
    assert np.array_equal(idx, bootstrap_indices(y, n_boot=100, seed=0))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_greedy_coreset_runs_on_gpu() -> None:
    x = torch.randn(1000, 64, device="cuda")
    sel = greedy_coreset(x, 100, proj_dim=16, seed=0)
    assert sel.device.type == "cuda" and len(set(sel.tolist())) == 100
