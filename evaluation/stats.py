"""Statistics for multi-seed paired policy comparisons (NumPy only).

Policies evaluated on the same (scenario, evaluation seed) replay an identical trace, so
comparisons are *paired* by seed. For a metric and a pair of policies (A, B) we analyse the
per-seed differences d_i = A_i - B_i:

* paired bootstrap 95 % CI of mean(d) (percentile method, resampling seeds);
* exact two-sided sign-flip permutation test of H0: the distribution of d is symmetric about 0
  (exact enumeration for n <= 16, Monte Carlo otherwise). It does not assume normality;
* Holm-Bonferroni adjustment across the family of comparisons reported together;
* effect sizes: Cohen's d_z = mean(d) / sd(d) and the matched-pairs rank-biserial correlation.

With 10 seeds the smallest attainable exact p-value is 2/1024 ~ 0.002; results should be read
together with the CIs and effect sizes, not as binary significance claims.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

NAN = float("nan")


def describe(x: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = x.size
    if n == 0:
        return {"n": 0, "mean": NAN, "sd": NAN, "median": NAN, "q25": NAN, "q75": NAN, "iqr": NAN,
                "ci_low": NAN, "ci_high": NAN, "min": NAN, "max": NAN}
    lo, hi = bootstrap_ci(x, n_boot=n_boot, seed=seed)
    q25, q75 = np.percentile(x, [25, 75])
    return {
        "n": int(n),
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(x)),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "ci_low": lo,
        "ci_high": hi,
        "min": float(x.min()),
        "max": float(x.max()),
    }


def bootstrap_ci(x: np.ndarray, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return NAN, NAN
    if x.size == 1 or np.all(x == x[0]):
        return float(x[0]) if x.size == 1 else float(x.mean()), float(x[0]) if x.size == 1 else float(x.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def sign_flip_pvalue(d: np.ndarray, n_mc: int = 20000, seed: int = 0) -> float:
    """Two-sided paired permutation (sign-flip) test on the mean difference."""
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    n = d.size
    if n == 0:
        return NAN
    if np.allclose(d, 0):
        return 1.0
    obs = abs(d.mean())
    if n <= 16:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)))
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice((-1.0, 1.0), size=(n_mc, n))
    stats = np.abs((signs * d).mean(axis=1))
    # count permutations at least as extreme (tolerance for float ties)
    return float(np.mean(stats >= obs - 1e-12))


def rank_biserial(d: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation in [-1, 1] (positive: A > B)."""
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d) & (d != 0)]
    if d.size == 0:
        return 0.0
    ranks = _rankdata(np.abs(d))
    total = ranks.sum()
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / total)


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, dtype=float)
    sa = a[order]
    i = 0
    while i < a.size:
        j = i
        while j + 1 < a.size and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def cohens_dz(d: np.ndarray) -> float:
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    if d.size < 2:
        return NAN
    sd = d.std(ddof=1)
    if sd == 0:
        return 0.0 if d.mean() == 0 else math.copysign(float("inf"), d.mean())
    return float(d.mean() / sd)


def paired_comparison(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict[str, float]:
    """Compare policy A against B on seeds where both have a finite value."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = ~np.isnan(a) & ~np.isnan(b)
    d = a[ok] - b[ok]
    lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=seed)
    mean_b = float(b[ok].mean()) if ok.any() else NAN
    return {
        "n_pairs": int(ok.sum()),
        "n_missing": int((~ok).sum()),
        "mean_a": float(a[ok].mean()) if ok.any() else NAN,
        "mean_b": mean_b,
        "mean_diff": float(d.mean()) if d.size else NAN,
        "diff_ci_low": lo,
        "diff_ci_high": hi,
        "rel_diff": float(d.mean() / mean_b) if d.size and mean_b not in (0.0,) and not math.isnan(mean_b) else NAN,
        "p_value": sign_flip_pvalue(d, seed=seed),
        "cohens_dz": cohens_dz(d),
        "rank_biserial": rank_biserial(d),
        "wins_a": int((d > 0).sum()),  # seeds where A > B (not "better": see metric direction)
        "wins_b": int((d < 0).sum()),
        "ties": int((d == 0).sum()),
    }


def holm_adjust(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (NaNs are passed through and not counted)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.size, np.nan)
    valid = np.nonzero(~np.isnan(p))[0]
    m = valid.size
    if m == 0:
        return out.tolist()
    order = valid[np.argsort(p[valid], kind="mergesort")]
    running = 0.0
    for k, i in enumerate(order):
        adj = min(1.0, (m - k) * p[i])
        running = max(running, adj)
        out[i] = running
    return out.tolist()


def pareto_front(points: list[tuple[str, float, float]]) -> list[str]:
    """Names of non-dominated points when minimising both coordinates."""
    front = []
    for name, x, y in points:
        if math.isnan(x) or math.isnan(y):
            continue
        dominated = any(
            (x2 <= x and y2 <= y) and (x2 < x or y2 < y)
            for n2, x2, y2 in points
            if n2 != name and not (math.isnan(x2) or math.isnan(y2))
        )
        if not dominated:
            front.append(name)
    return front
