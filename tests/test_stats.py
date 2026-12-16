import math

import numpy as np
import pytest

from evaluation.stats import (
    bootstrap_ci,
    cohens_dz,
    describe,
    holm_adjust,
    paired_comparison,
    pareto_front,
    rank_biserial,
    sign_flip_pvalue,
)


def test_describe_basic_and_nan_handling():
    d = describe(np.array([1.0, 2.0, 3.0, 4.0, np.nan]))
    assert d["n"] == 4 and d["mean"] == 2.5 and d["median"] == 2.5
    assert d["iqr"] == pytest.approx(1.5)
    assert d["ci_low"] <= 2.5 <= d["ci_high"]
    assert describe(np.array([]))["n"] == 0


def test_bootstrap_ci_degenerate_and_deterministic():
    assert bootstrap_ci(np.array([3.0, 3.0, 3.0])) == (3.0, 3.0)
    x = np.random.default_rng(0).normal(size=20)
    assert bootstrap_ci(x, seed=1) == bootstrap_ci(x, seed=1)


def test_sign_flip_exact_pvalue():
    d = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # only the all-plus and all-minus sign vectors are as extreme: 2 / 32
    assert sign_flip_pvalue(d) == pytest.approx(2 / 32)
    assert sign_flip_pvalue(np.zeros(5)) == 1.0
    assert sign_flip_pvalue(np.array([1.0, -1.0, 1.0, -1.0])) == pytest.approx(1.0)


def test_sign_flip_monte_carlo_for_large_n():
    d = np.random.default_rng(0).normal(loc=1.0, size=30)
    assert sign_flip_pvalue(d) < 0.01


def test_holm_adjustment():
    adj = holm_adjust([0.01, 0.04, 0.03, float("nan")])
    assert adj[0] == pytest.approx(0.03)
    assert adj[2] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.06)  # monotone
    assert math.isnan(adj[3])


def test_effect_sizes():
    assert rank_biserial(np.array([1.0, 2.0, 3.0])) == 1.0
    assert rank_biserial(np.array([-1.0, -2.0])) == -1.0
    assert cohens_dz(np.array([1.0, 1.0, 1.0])) == math.inf
    assert cohens_dz(np.array([1.0, 3.0])) == pytest.approx(2.0 / np.std([1.0, 3.0], ddof=1))


def test_paired_comparison_uses_only_complete_pairs():
    a = np.array([2.0, 3.0, np.nan, 5.0])
    b = np.array([1.0, 1.0, 1.0, 1.0])
    r = paired_comparison(a, b)
    assert r["n_pairs"] == 3 and r["n_missing"] == 1
    assert r["mean_diff"] == pytest.approx((1 + 2 + 4) / 3)
    assert r["wins_a"] == 3 and r["diff_ci_low"] > 0


def test_pareto_front():
    pts = [("a", 1.0, 5.0), ("b", 2.0, 2.0), ("c", 3.0, 3.0), ("d", 5.0, 1.0), ("e", float("nan"), 0.0)]
    assert pareto_front(pts) == ["a", "b", "d"]
