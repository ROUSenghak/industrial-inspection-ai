"""Threshold-free ranking metrics: AUROC and average precision.

Plain NumPy, same definitions as scikit-learn's ``roc_auc_score`` and
``average_precision_score`` (no interpolation), so results are comparable.
Higher score = more anomalous; label 1 = defective.
"""

from __future__ import annotations

import numpy as np


def _check(scores, labels) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels).ravel().astype(bool)
    if s.shape != y.shape:
        raise ValueError(f"scores {s.shape} and labels {y.shape} differ in size")
    if y.all() or not y.any():
        raise ValueError("Both classes must be present")
    if not np.isfinite(s).all():
        raise ValueError("Scores contain NaN or inf")
    return s, y


def auroc(scores, labels) -> float:
    """P(score of a random positive > score of a random negative), ties count 1/2.

    Computed with the Mann-Whitney U statistic over average ranks.
    """
    s, y = _check(scores, labels)
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(counts) - (counts - 1) / 2.0  # 1-based average rank per distinct value
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    u = avg_rank[inv][y].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def average_precision(scores, labels) -> float:
    """AP = sum_k (R_k - R_{k-1}) P_k over the distinct score thresholds, descending."""
    s, y = _check(scores, labels)
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    last_of_tie = np.r_[s[1:] != s[:-1], True]  # one operating point per distinct score
    tp = np.cumsum(y)[last_of_tie]
    fp = np.cumsum(~y)[last_of_tie]
    precision = tp / (tp + fp)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def evaluate(image_scores, labels, maps, masks, defect_types) -> dict:
    """Image and pixel AUROC / AP, plus image AUROC of each defect type against the normal images.

    ``maps`` and ``masks`` are ``(N, 1, H, W)`` arrays at the same resolution.
    """
    s, y = np.asarray(image_scores), np.asarray(labels)
    m, t, d = np.asarray(maps).ravel(), np.asarray(masks).ravel(), np.asarray(defect_types)
    per_defect = {k: round(auroc(s[(d == k) | (y == 0)], y[(d == k) | (y == 0)]), 4) for k in sorted(set(d[y == 1]))}
    return {
        "image_auroc": round(auroc(s, y), 4),
        "image_ap": round(average_precision(s, y), 4),
        "pixel_auroc": round(auroc(m, t), 4),
        "pixel_ap": round(average_precision(m, t), 4),
        "image_auroc_per_defect": per_defect,
    }


def bootstrap_indices(labels, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """``(n_boot, N)`` resampling indices, drawn with replacement *within* each class.

    Stratifying keeps the class counts fixed, so every resample has both classes.
    Use the same indices for two models to get a paired interval for their difference.
    """
    y = np.asarray(labels).ravel().astype(bool)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    return np.concatenate([rng.choice(pos, (n_boot, len(pos))), rng.choice(neg, (n_boot, len(neg)))], axis=1)


def percentile_ci(values, level: float = 0.95) -> list[float]:
    """Percentile bootstrap interval ``[lo, hi]`` of an array of resampled statistics."""
    a = (1 - level) / 2 * 100
    return [round(float(np.percentile(values, a)), 4), round(float(np.percentile(values, 100 - a)), 4)]


def bootstrap_image_metrics(image_scores, labels, idx: np.ndarray) -> dict:
    """Image AUROC and AP for each bootstrap resample ``idx`` (from ``bootstrap_indices``)."""
    s, y = np.asarray(image_scores), np.asarray(labels)
    return {"image_auroc": np.array([auroc(s[i], y[i]) for i in idx]),
            "image_ap": np.array([average_precision(s[i], y[i]) for i in idx])}


# --- Pixel metrics with image-level bootstrap -------------------------------------------------
# Exact pixel AUROC over ~7M pixels costs about a second, too slow for thousands of resamples.
# Instead, each image's pixel scores are counted in shared bins, separately for normal and
# defective pixels. A resample of images is then a weighted sum of these per-image histograms,
# and AUROC / AP follow from cumulative counts. Bins are quantiles of all pixel scores, so ties
# inside a bin (counted 1/2 for AUROC) stay rare; tests check the error against the exact values.


def pixel_histograms(maps, masks, bins: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Per-image counts of defective (``pos``) and normal (``neg``) pixels in shared quantile bins.

    ``maps`` and ``masks`` are ``(N, 1, H, W)``. Returns two ``(N, n_bins)`` int64 arrays, bins in
    increasing score order.
    """
    m = np.asarray(maps, dtype=np.float64).reshape(len(maps), -1)
    t = np.asarray(masks).reshape(len(masks), -1) > 0.5
    edges = np.unique(np.quantile(m, np.linspace(0, 1, bins + 1)[1:-1]))
    b = np.searchsorted(edges, m, side="right")  # bin index in [0, len(edges)]
    n_bins = len(edges) + 1
    pos = np.stack([np.bincount(bi[ti], minlength=n_bins) for bi, ti in zip(b, t)])
    neg = np.stack([np.bincount(bi[~ti], minlength=n_bins) for bi, ti in zip(b, t)])
    return pos, neg


def metrics_from_counts(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """AUROC and AP from binned counts ``(..., n_bins)``; ties within a bin count 1/2 for AUROC."""
    pos, neg = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    neg_below = np.cumsum(neg, axis=-1) - neg
    auc = (pos * (neg_below + 0.5 * neg)).sum(-1) / (pos.sum(-1) * neg.sum(-1))
    tp, fp = np.cumsum(pos[..., ::-1], axis=-1), np.cumsum(neg[..., ::-1], axis=-1)  # thresholds high -> low
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = tp / tp[..., -1:]
    ap = (np.diff(recall, axis=-1, prepend=0.0) * precision).sum(-1)
    return auc, ap


def bootstrap_pixel_metrics(pos: np.ndarray, neg: np.ndarray, idx: np.ndarray) -> dict:
    """Pixel AUROC and AP for each image-level resample ``idx`` ``(n_boot, N)``."""
    w = np.stack([np.bincount(i, minlength=len(pos)) for i in idx]).astype(np.float64)  # (n_boot, N) multiplicities
    auc, ap = metrics_from_counts(w @ pos, w @ neg)
    return {"pixel_auroc": auc, "pixel_ap": ap}
