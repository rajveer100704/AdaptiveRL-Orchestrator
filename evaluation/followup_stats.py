"""Registered statistical procedures of the fallback-ranking follow-up.

Implements exactly what ``docs/fallback_ranking_followup_registration.yaml`` (version 1.0) specifies
in ``analysis`` and ``acceptance``; nothing here is tuned to data:

* exact one-sided sign-flip test over all 2^K sign patterns of the checkpoint values (observed
  pattern included, float tolerance 1e-12);
* Holm step-down adjustment over the ten confirmatory p-values;
* hierarchical percentile bootstrap (10,000 resamples, ``numpy.random.default_rng(0)``): resample
  checkpoints with replacement, then seeds within each resampled checkpoint;
* the pass rule: Holm-adjusted one-sided p < alpha AND the one-sided 97.5 % bound on the
  alternative side of the boundary.

Data layout used throughout: ``a`` and ``b`` are float arrays of shape (K, S) holding the per-seed
episode metric of arm A and arm B for each of K checkpoints and S paired seeds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

ALPHA_ONE_SIDED = 0.025
N_BOOT = 10_000
BOOT_SEED = 0
TOL = 1e-12

Statistic = Literal["delta", "rho", "logratio"]
Direction = Literal["greater", "less"]  # alternative hypothesis: mu > c  or  mu < c


def checkpoint_values(a: np.ndarray, b: np.ndarray, statistic: Statistic) -> np.ndarray:
    """Per-checkpoint statistic: Delta_k = mean_s(a - b); rho_k = Delta_k / mean_s(b);
    logratio_k = mean_s(log(a / b))."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("a and b must be (K, S) arrays of equal shape")
    if statistic == "delta":
        return (a - b).mean(axis=1)
    if statistic == "rho":
        return (a - b).mean(axis=1) / b.mean(axis=1)
    if statistic == "logratio":
        return np.log(a / b).mean(axis=1)
    raise ValueError(statistic)


def sign_patterns(k: int) -> np.ndarray:
    """All 2^k sign vectors as a (2^k, k) array of +-1 (row 0 is all +1)."""
    idx = np.arange(2**k, dtype=np.int64)[:, None]
    bits = (idx >> np.arange(k, dtype=np.int64)) & 1
    return 1 - 2 * bits.astype(np.int8)


def sign_flip_p(y: np.ndarray, direction: Direction) -> float:
    """Exact one-sided sign-flip p-value of H0 symmetric about 0 for the shifted values ``y``.

    greater: p = #{e: mean(e*y) >= mean(y)} / 2^K ;  less: p = #{e: mean(e*y) <= mean(y)} / 2^K.
    """
    y = np.asarray(y, dtype=float)
    pats = sign_patterns(len(y))
    means = pats @ y / len(y)
    obs = float(y.mean())
    if direction == "greater":
        count = int(np.sum(means >= obs - TOL))
    else:
        count = int(np.sum(means <= obs + TOL))
    return count / len(means)


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def hierarchical_bootstrap(a: np.ndarray, b: np.ndarray, statistic: Statistic, n_boot: int = N_BOOT,
                           seed: int = BOOT_SEED) -> np.ndarray:
    """Bootstrap distribution of the mean over checkpoints of the checkpoint statistic.

    Each replicate resamples K checkpoints with replacement, then S seeds with replacement within
    every resampled checkpoint, and recomputes the checkpoint statistic from the resampled seeds
    (so rho is recomputed per resampled checkpoint).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    k, s = a.shape
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for i in range(n_boot):
        ck = np.asarray(rng.integers(0, k, size=k))
        sd = np.asarray(rng.integers(0, s, size=(k, s)))
        aa = a[ck[:, None], sd]
        bb = b[ck[:, None], sd]
        out[i] = checkpoint_values(aa, bb, statistic).mean()
    return out


@dataclass
class TestResult:
    test_id: str
    statistic: Statistic
    direction: Direction
    boundary: float
    k_values: list[float]
    estimate: float
    p_one_sided: float
    bound_one_sided: float
    ci95: tuple[float, float]
    n_favourable: int
    n_unfavourable: int
    p_holm: float | None = None
    passed: bool | None = None
    notes: list[str] = field(default_factory=list)


def run_test(test_id: str, a: np.ndarray, b: np.ndarray, statistic: Statistic, direction: Direction,
             boundary: float, n_boot: int = N_BOOT) -> TestResult:
    """One registered test before multiplicity adjustment.

    ``boundary`` c is the H0 boundary: 0 for superiority, -0.005 for success non-inferiority,
    +0.10 for p99 non-inferiority (rho). Y_k = X_k - c.
    """
    x = checkpoint_values(a, b, statistic)
    y = x - boundary
    p = sign_flip_p(y, direction)
    boot = hierarchical_bootstrap(a, b, statistic, n_boot=n_boot)
    lo95, hi95 = np.percentile(boot, [2.5, 97.5])
    bound = float(lo95 if direction == "greater" else hi95)
    if direction == "greater":
        fav, unfav = int(np.sum(x > 0)), int(np.sum(x < 0))
    else:
        fav, unfav = int(np.sum(x < 0)), int(np.sum(x > 0))
    return TestResult(test_id, statistic, direction, boundary, [float(v) for v in x], float(x.mean()), p, bound,
                      (float(lo95), float(hi95)), fav, unfav)


def apply_holm_and_pass_rule(results: list[TestResult], alpha: float = ALPHA_ONE_SIDED) -> None:
    """Holm over exactly these results; pass = adjusted p < alpha AND bound beyond the boundary."""
    adj = holm([r.p_one_sided for r in results])
    for r, pa in zip(results, adj, strict=True):
        r.p_holm = float(pa)
        bound_ok = r.bound_one_sided > r.boundary if r.direction == "greater" else r.bound_one_sided < r.boundary
        r.passed = bool(pa < alpha and bound_ok)
        if (pa < alpha) != bound_ok:
            r.notes.append("exact test and bootstrap bound disagree: fails (conservative rule)")


def harm_flag(a: np.ndarray, b: np.ndarray, margin: float, relative: bool, n_boot: int = N_BOOT) -> dict:
    """Registered harm rule: point estimate beyond the margin (harmful direction = higher) AND the
    two-sided 95 % hierarchical CI excludes 0 in the harmful direction."""
    stat: Statistic = "rho" if relative else "delta"
    x = checkpoint_values(a, b, stat)
    boot = hierarchical_bootstrap(a, b, stat, n_boot=n_boot)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    est = float(x.mean())
    return {"statistic": stat, "estimate": est, "ci95": [float(lo), float(hi)], "margin": margin,
            "flag": bool(est > margin and lo > 0)}
