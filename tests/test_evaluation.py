"""Bootstrap helpers, binned pixel metrics and profiling utilities."""

from __future__ import annotations

import numpy as np
import torch

from inspection.evaluation.metrics import (
    auroc,
    average_precision,
    bootstrap_image_metrics,
    bootstrap_indices,
    bootstrap_pixel_metrics,
    metrics_from_counts,
    percentile_ci,
    pixel_histograms,
)
from inspection.evaluation.profiling import n_params, single_image_latency


def _fake_maps(n=12, size=32, seed=0):
    rng = np.random.default_rng(seed)
    masks = np.zeros((n, 1, size, size))
    masks[n // 2 :, :, 8:16, 8:20] = 1  # half the images defective
    maps = rng.gamma(2.0, 1.0, masks.shape) + 1.5 * masks * rng.random(masks.shape)
    return maps, masks


def test_binned_metrics_are_exact_when_every_value_has_its_own_bin() -> None:
    maps, masks = _fake_maps(n=6, size=24)  # 3,456 pixels
    pos, neg = pixel_histograms(maps, masks, bins=10_000)  # more bins than pixels
    auc, ap = metrics_from_counts(pos.sum(0), neg.sum(0))
    assert np.isclose(auc, auroc(maps, masks))
    assert np.isclose(ap, average_precision(maps, masks))


def test_binned_metrics_close_to_exact_with_quantile_bins() -> None:
    maps, masks = _fake_maps()
    pos, neg = pixel_histograms(maps, masks, bins=512)
    auc, ap = metrics_from_counts(pos.sum(0), neg.sum(0))
    assert abs(auc - auroc(maps, masks)) < 2e-3
    assert abs(ap - average_precision(maps, masks)) < 5e-3


def test_pixel_bootstrap_identity_resample_and_shapes() -> None:
    maps, masks = _fake_maps()
    pos, neg = pixel_histograms(maps, masks)
    labels = masks.reshape(len(masks), -1).max(1)
    idx = bootstrap_indices(labels, n_boot=50, seed=1)
    out = bootstrap_pixel_metrics(pos, neg, idx)
    assert out["pixel_auroc"].shape == (50,) and out["pixel_ap"].shape == (50,)
    same = bootstrap_pixel_metrics(pos, neg, np.arange(len(pos))[None])  # one resample = the sample itself
    auc, ap = metrics_from_counts(pos.sum(0), neg.sum(0))
    assert np.isclose(same["pixel_auroc"][0], auc) and np.isclose(same["pixel_ap"][0], ap)


def test_image_bootstrap_and_percentile_ci() -> None:
    y = np.r_[np.zeros(10), np.ones(15)]
    s = y + np.random.default_rng(0).normal(0, 0.8, len(y))
    boot = bootstrap_image_metrics(s, y, bootstrap_indices(y, 200, seed=0))
    lo, hi = percentile_ci(boot["image_auroc"])
    assert 0 <= lo <= auroc(s, y) <= hi <= 1


def test_single_image_latency_on_cpu() -> None:
    net = torch.nn.Conv2d(3, 1, 3, padding=1)
    out = single_image_latency(lambda x: net(x).detach(), torch.rand(4, 3, 16, 16), torch.device("cpu"), n=5, warmup=1)
    assert set(out) == {"p50_ms", "p95_ms", "n"} and out["p95_ms"] >= out["p50_ms"] > 0
    assert n_params(net) == 3 * 9 + 1
