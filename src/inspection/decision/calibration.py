"""Calibrated decisions from normal-only calibration scores.

Setting: ``s`` is an image anomaly score (higher = more anomalous) and ``cal`` holds the scores of
``n`` held-out normal images (the calibration split, never used to fit or select the model).

* **Split-conformal p-value**: ``p(s) = (1 + #{cal >= s}) / (n + 1)``. If a new normal image's score
  is exchangeable with ``cal``, then ``P(p <= a) <= a`` for every ``a``, marginally over the draw
  of the calibration set and the new image. It is a rank, **not** a probability that the part is defective.
* ``p <= a`` is the same rule as "score above the k-th largest calibration score", ``k = floor(a (n + 1))``.
  So p-values add no information beyond an order-statistic threshold; they make the guarantee explicit
  and comparable across detectors whose scores live on different scales.
* For one fixed calibration set the false-alarm rate of that rule is random: ``Beta(k, n + 1 - k)``.
  ``fpr_upper_bound`` gives the bound that holds with probability ``1 - delta`` over calibration draws.
* Normal-only calibration says nothing about missed defects; those are only measured on the test set.

Binomial and beta-binomial helpers are written with ``math.lgamma`` because SciPy is not a dependency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PASS, REVIEW, REJECT = "PASS", "HUMAN REVIEW", "REJECT"
DECISIONS = (PASS, REVIEW, REJECT)


def conformal_pvalues(cal_scores, scores) -> np.ndarray:
    """``(1 + #{cal >= s}) / (n + 1)`` for each score ``s``; values in ``[1/(n+1), 1]``."""
    cal = np.sort(np.asarray(cal_scores, dtype=np.float64))
    s = np.asarray(scores, dtype=np.float64)
    if cal.size == 0 or not np.isfinite(cal).all() or not np.isfinite(s).all():
        raise ValueError("Calibration and test scores must be non-empty and finite")
    n_ge = cal.size - np.searchsorted(cal, s, side="left")
    return (1.0 + n_ge) / (cal.size + 1.0)


def rank_for(alpha: float, n: int) -> int:
    """``k = floor(alpha (n + 1))``: ``p <= alpha`` iff the score exceeds the k-th largest of ``n`` calibration scores."""
    return min(math.floor(alpha * (n + 1) + 1e-9), n + 1)  # 1e-9: 0.29 * 100 must give 29, not 28


def score_threshold(cal_scores, alpha: float) -> float:
    """Score ``t`` with ``p <= alpha  <=>  s > t``. ``inf`` if ``alpha < 1/(n+1)`` (never reached)."""
    cal = np.sort(np.asarray(cal_scores, dtype=np.float64))[::-1]
    k = rank_for(alpha, cal.size)
    if k == 0:
        return math.inf
    return float(cal[k - 1]) if k <= cal.size else -math.inf


@dataclass(frozen=True)
class Policy:
    """Two p-value levels: REJECT if ``p <= alpha_reject``, HUMAN REVIEW if ``p <= alpha_review``, else PASS."""

    alpha_reject: float
    alpha_review: float

    def __post_init__(self) -> None:
        if not 0 < self.alpha_reject <= self.alpha_review < 1:
            raise ValueError(f"Need 0 < alpha_reject <= alpha_review < 1, got {self}")


def decide(pvalues, policy: Policy) -> np.ndarray:
    """PASS / HUMAN REVIEW / REJECT for each p-value."""
    p = np.asarray(pvalues, dtype=np.float64)
    return np.where(p <= policy.alpha_reject, REJECT, np.where(p <= policy.alpha_review, REVIEW, PASS))


# --- Finite-sample statistics -------------------------------------------------------------------------


def _binom_cdf(x: int, n: int, t: float) -> float:
    """``P(Binomial(n, t) <= x)``."""
    if x < 0:
        return 0.0
    if x >= n or t <= 0.0:
        return 1.0
    if t >= 1.0:
        return 0.0
    lt, l1t = math.log(t), math.log1p(-t)
    c = math.lgamma(n + 1)
    return min(1.0, sum(math.exp(c - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lt + (n - j) * l1t)
                        for j in range(x + 1)))


def _invert(g, target: float) -> float:
    """``t`` in ``[0, 1]`` with ``g(t) = target``, for ``g`` increasing (bisection)."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if g(mid) < target else (lo, mid)
    return (lo + hi) / 2


def clopper_pearson(x: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (conservative) confidence interval for a binomial proportion ``x / n``."""
    if n <= 0 or not 0 <= x <= n:
        raise ValueError(f"Need 0 <= x <= n and n > 0, got x={x}, n={n}")
    a = (1 - level) / 2
    lo = 0.0 if x == 0 else _invert(lambda t: 1 - _binom_cdf(x - 1, n, t), a)
    hi = 1.0 if x == n else _invert(lambda t: 1 - _binom_cdf(x, n, t), 1 - a)
    return lo, hi


def fpr_upper_bound(n: int, k: int, delta: float = 0.05) -> float:
    """Upper bound on the false-alarm rate of "score > k-th largest of n calibration normals",
    valid with probability ``1 - delta`` over the draw of the calibration set.

    That rate is ``Beta(k, n + 1 - k)`` distributed (continuous scores), and
    ``P(Beta(k, n + 1 - k) <= t) = P(Binomial(n, t) >= k)``. For ``k = 1`` this is ``1 - delta ** (1 / n)``.
    """
    if k <= 0:
        return 0.0
    if k > n:
        return 1.0
    return _invert(lambda t: 1 - _binom_cdf(k - 1, n, t), 1 - delta)


def exceedance_tail(x: int, m: int, n: int, k: int) -> float:
    """``P(X >= x)``, X = how many of ``m`` new normal scores exceed the k-th largest of ``n`` calibration scores.

    Under exchangeability of all ``n + m`` scores, ``X ~ BetaBinomial(m, k, n + 1 - k)``. A small value
    means the new normals score higher than the calibration normals would predict (a shift).
    """
    if k <= 0:
        return 1.0 if x <= 0 else 0.0
    a, b = k, n + 1 - k
    lbeta = lambda u, v: math.lgamma(u) + math.lgamma(v) - math.lgamma(u + v)  # noqa: E731
    c = math.lgamma(m + 1) - lbeta(a, b)
    return min(1.0, sum(math.exp(c - math.lgamma(j + 1) - math.lgamma(m - j + 1) + lbeta(j + a, m - j + b))
                        for j in range(max(x, 0), m + 1)))


def _rate(hit: np.ndarray, group: np.ndarray, level: float) -> dict:
    x, n = int((hit & group).sum()), int(group.sum())
    if n == 0:
        return {"x": 0, "n": 0, "rate": None, "ci": None}
    lo, hi = clopper_pearson(x, n, level)
    return {"x": x, "n": n, "rate": round(x / n, 4), "ci": [round(lo, 4), round(hi, 4)]}


def evaluate_policy(cal_scores, scores, labels, policy: Policy, defect_types=None, level: float = 0.95) -> dict:
    """What the policy does on labelled images (the test set: reporting only), with exact binomial CIs.

    Returns the thresholds and calibration-side guarantees, decision counts, false-reject and flag rates
    on normals, detection / reject / miss rates on defectives (per defect type if given), the share of
    automatic decisions and their error rate, and the exchangeability check for the normal images.
    """
    cal = np.asarray(cal_scores, dtype=np.float64)
    n = cal.size
    y = np.asarray(labels).astype(bool)
    d = decide(conformal_pvalues(cal, scores), policy)
    k_rej, k_rev = rank_for(policy.alpha_reject, n), rank_for(policy.alpha_review, n)
    every = np.ones_like(y)
    auto = d != REVIEW
    wrong = (d == REJECT) & ~y | (d == PASS) & y
    out = {
        "policy": {"alpha_reject": policy.alpha_reject, "alpha_review": policy.alpha_review},
        "calibration": {
            "n": n, "k_reject": k_rej, "k_review": k_rev,
            "reject_threshold": score_threshold(cal, policy.alpha_reject),
            "review_threshold": score_threshold(cal, policy.alpha_review),
            "reject_attainable": k_rej >= 1,
            # exact for continuous scores: P(REJECT | normal) = k / (n + 1) <= alpha
            "normal_reject_rate_marginal": round(k_rej / (n + 1), 4),
            "normal_flag_rate_marginal": round(k_rev / (n + 1), 4),
            f"normal_reject_rate_upper_{level}": round(fpr_upper_bound(n, k_rej, 1 - level), 4),
            f"normal_flag_rate_upper_{level}": round(fpr_upper_bound(n, k_rev, 1 - level), 4),
        },
        "counts": {
            "normal": {k: int(((d == k) & ~y).sum()) for k in DECISIONS},
            "defective": {k: int(((d == k) & y).sum()) for k in DECISIONS},
        },
        "normal_false_reject_rate": _rate(d == REJECT, ~y, level),
        "normal_flag_rate": _rate(d != PASS, ~y, level),
        "defect_detection_rate": _rate(d != PASS, y, level),  # rejected or sent to review
        "defect_reject_rate": _rate(d == REJECT, y, level),
        "defect_miss_rate": _rate(d == PASS, y, level),
        "review_rate": _rate(d == REVIEW, every, level),
        "automatic_error_rate": _rate(wrong, auto, level),
        "exchangeability": {
            "normals_above_reject_threshold": int(((d == REJECT) & ~y).sum()),
            "expected": round(int((~y).sum()) * k_rej / (n + 1), 3),
            "tail_probability": round(exceedance_tail(int(((d == REJECT) & ~y).sum()), int((~y).sum()), n, k_rej), 4),
        },
    }
    if defect_types is not None:
        dt = np.asarray(defect_types)
        out["defect_miss_rate_per_type"] = {t: _rate(d == PASS, dt == t, level) for t in sorted(set(dt[y]))}
    return out
