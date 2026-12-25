"""Capacity diagnostics: return/R^2 helpers and a one-episode rollout on the training env."""

import numpy as np

from rl.cluster_sim import ACT_NOOP, ACT_SPAWN
from rl.capacity_diagnostics import analyse, explained_variance, heldout_r2, returns_to_go, rollout


def test_returns_to_go_discounting():
    g = returns_to_go(np.array([1.0, 1.0, 1.0]), gamma=0.5)
    assert np.allclose(g, [1.75, 1.5, 1.0])


def test_explained_variance_and_heldout_r2():
    y = np.arange(20, dtype=float)
    assert explained_variance(y, y) == 1.0
    assert abs(explained_variance(np.full(20, y.mean()), y)) < 1e-12
    x = y[:, None]
    ep = np.arange(20) // 2  # 10 "episodes" of 2 steps
    assert heldout_r2(x, 3 * y + 1, ep) > 0.999
    assert heldout_r2(np.random.default_rng(0).normal(size=(20, 1)), y, ep) < 0.5


def test_rollout_records_every_decision_and_counts_spawns():
    d = rollout(lambda o: [ACT_SPAWN, ACT_NOOP, ACT_NOOP], episodes=1, seed0=5000)  # always spawn CPU
    T = int(d["duration"][0])
    assert len(d["reward"]) == T // 5
    assert d["spawn_actions"].sum() == len(d["reward"]) and d["term_actions"].sum() == 0
    c = d["counters"]
    # 30 s cooldown and a 10-worker pool cap: most spawn requests are blocked, some executed
    assert c["spawns"] >= 1 and c["spawns_blocked"] > c["spawns"]
    res = analyse(d, None, 5)
    assert res["steps"] == len(d["reward"]) and abs(sum(res["reward_share"].values()) - 1) < 1e-3
