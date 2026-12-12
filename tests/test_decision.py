"""Tests for conformal p-values, thresholds, the three-way policy and the finite-sample helpers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from inspection.decision import (
    PASS,
    REJECT,
    REVIEW,
    Policy,
    clopper_pearson,
    conformal_pvalues,
    decide,
    evaluate_policy,
    exceedance_tail,
    fpr_upper_bound,
    rank_for,
    score_threshold,
)


def test_pvalue_definition_and_range() -> None:
    cal = [1.0, 2.0, 3.0, 4.0]
    p = conformal_pvalues(cal, [0.0, 2.0, 2.5, 4.0, 9.0])
    # (1 + #{cal >= s}) / 5; ties count as ">=" (conservative)
    assert np.allclose(p, [5 / 5, 4 / 5, 3 / 5, 2 / 5, 1 / 5])
    with pytest.raises(ValueError):
        conformal_pvalues([], [1.0])
    with pytest.raises(ValueError):
        conformal_pvalues(cal, [np.nan])


@pytest.mark.parametrize("alpha", [0.01, 0.025, 0.05, 0.1, 0.2, 0.29, 0.5])
def test_threshold_is_equivalent_to_pvalue_rule(alpha) -> None:
    rng = np.random.default_rng(0)
    cal, s = rng.normal(size=43), rng.normal(scale=1.5, size=2000)
    t = score_threshold(cal, alpha)
    assert np.array_equal(conformal_pvalues(cal, s) <= alpha, s > t)


def test_rank_and_unattainable_level() -> None:
    assert rank_for(0.29, 99) == 29  # float floor guard
    assert rank_for(0.025, 43) == 1 and rank_for(0.1, 43) == 4
    assert score_threshold([1.0, 2.0, 3.0], 0.2) == math.inf  # 0.2 < 1/4: no p-value is that small
    assert score_threshold([1.0, 2.0, 3.0], 0.25) == 3.0


def test_marginal_validity_by_simulation() -> None:
    """P(p <= alpha | normal) = floor(alpha (n+1)) / (n+1) <= alpha over calibration draws."""
    rng = np.random.default_rng(1)
    n, alpha = 43, 0.1
    hits = [conformal_pvalues(rng.normal(size=n), rng.normal(size=1))[0] <= alpha for _ in range(20000)]
    assert abs(np.mean(hits) - 4 / 44) < 0.006 and np.mean(hits) <= alpha


def test_decision_boundaries() -> None:
    pol = Policy(alpha_reject=0.05, alpha_review=0.2)
    assert decide([0.01, 0.05, 0.050001, 0.2, 0.21, 1.0], pol).tolist() == [REJECT, REJECT, REVIEW, REVIEW, PASS, PASS]
    assert decide([0.05, 0.06], Policy(0.05, 0.05)).tolist() == [REJECT, PASS]  # no review band
    for bad in [(0.2, 0.1), (0.0, 0.1), (0.1, 1.0)]:
        with pytest.raises(ValueError):
            Policy(*bad)


def test_clopper_pearson_known_values() -> None:
    lo, hi = clopper_pearson(0, 20)
    assert lo == 0 and abs(hi - (1 - 0.025 ** (1 / 20))) < 1e-9  # closed form when x = 0
    lo, hi = clopper_pearson(5, 10)
    assert abs(lo - 0.187086) < 1e-5 and abs(hi - 0.812914) < 1e-5  # published values
    with pytest.raises(ValueError):
        clopper_pearson(3, 2)


def test_fpr_upper_bound() -> None:
    assert abs(fpr_upper_bound(43, 1, 0.05) - (1 - 0.05 ** (1 / 43))) < 1e-9  # Beta(1, n) closed form
    # Monte Carlo: the realized FPR (Beta(4, 40)) exceeds the bound in about 5% of calibration draws
    rng = np.random.default_rng(2)
    b = fpr_upper_bound(43, 4, 0.05)
    assert abs(np.mean(rng.beta(4, 40, size=200000) > b) - 0.05) < 0.003


def test_exceedance_tail_is_a_distribution() -> None:
    m, n, k = 20, 43, 1
    pmf = [exceedance_tail(x, m, n, k) - exceedance_tail(x + 1, m, n, k) for x in range(m + 1)]
    assert abs(sum(pmf) - 1) < 1e-9 and exceedance_tail(0, m, n, k) == pytest.approx(1.0)
    assert abs(sum(x * q for x, q in enumerate(pmf)) - m * k / (n + 1)) < 1e-9  # mean m k / (n+1)


def test_evaluate_policy_counts() -> None:
    cal = np.arange(1, 20, dtype=float)  # n = 19, so 1/(n+1) = 0.05
    scores = np.array([0.5, 10.5, 19.5, 30.0, 0.0, 18.5])
    labels = np.array([0, 0, 0, 1, 1, 1])
    r = evaluate_policy(cal, scores, labels, Policy(0.05, 0.1), ["good"] * 3 + ["a", "a", "b"])
    assert r["calibration"]["reject_threshold"] == 19.0 and r["calibration"]["review_threshold"] == 18.0
    assert r["counts"]["normal"] == {PASS: 2, REVIEW: 0, REJECT: 1}
    assert r["counts"]["defective"] == {PASS: 1, REVIEW: 1, REJECT: 1}
    assert r["defect_miss_rate"]["x"] == 1 and r["defect_miss_rate_per_type"]["a"]["rate"] == 0.5
    assert r["review_rate"]["x"] == 1 and r["automatic_error_rate"] == {**r["automatic_error_rate"], "x": 2, "n": 5}
