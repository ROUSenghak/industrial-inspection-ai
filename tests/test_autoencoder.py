"""Tests for the ranking metrics and the autoencoder baseline."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from inspection.evaluation.metrics import auroc, average_precision
from inspection.models.autoencoder import ConvAutoencoder, anomaly_map, image_score


def test_metrics_match_scikit_learn_doc_example() -> None:
    # Values printed in the scikit-learn docs for roc_auc_score / average_precision_score.
    s, y = [0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]
    assert auroc(s, y) == pytest.approx(0.75)
    assert average_precision(s, y) == pytest.approx(0.8333333)


def test_metrics_extremes_and_ties() -> None:
    y = [0, 0, 1, 1]
    assert auroc([0, 1, 2, 3], y) == 1.0 and auroc([3, 2, 1, 0], y) == 0.0
    assert auroc([1, 1, 1, 1], y) == 0.5  # ties count one half
    assert average_precision([1, 1, 1, 1], y) == pytest.approx(0.5)  # = prevalence
    assert average_precision([0, 1, 2, 3], y) == 1.0


def test_auroc_equals_pairwise_definition() -> None:
    rng = np.random.default_rng(0)
    s, y = rng.integers(0, 5, 200).astype(float), rng.integers(0, 2, 200)  # many ties
    pos, neg = s[y == 1][:, None], s[y == 0][None, :]
    assert auroc(s, y) == pytest.approx(((pos > neg) + 0.5 * (pos == neg)).mean())


def test_metrics_reject_single_class() -> None:
    with pytest.raises(ValueError):
        auroc([0.1, 0.2], [1, 1])


def test_autoencoder_shapes_range_and_scores() -> None:
    model = ConvAutoencoder()
    x = torch.rand(2, 3, 256, 256)
    recon = model(x)
    assert recon.shape == x.shape and recon.min() >= 0 and recon.max() <= 1
    assert model.encoder(x).shape == (2, 32, 8, 8)

    amap = anomaly_map(x, x.clone(), blur_sigma=4.0)
    assert amap.shape == (2, 1, 256, 256) and amap.abs().max() == 0  # perfect recon -> zero map

    y = x.clone()
    y[1, :, 100:110, 100:110] = 1 - y[1, :, 100:110, 100:110]  # corrupt image 1 only
    s = image_score(anomaly_map(x, y, blur_sigma=4.0))
    assert s[0] == 0 and s[1] > 0
