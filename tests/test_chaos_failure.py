"""Chaos scenarios on the real simulator (replaces earlier arithmetic-only placeholder tests)."""

import numpy as np

from evaluation.metrics import compute_episode_metrics
from rl.cluster_sim import ClusterSimulator
from rl.policies import make_router, make_scaler
from rl.scenarios import generate_trace, load_scenario


def _run(scenario, router="least_loaded", scaler="threshold", seed=0, overrides=None):
    cfg = load_scenario(scenario, overrides)
    res = ClusterSimulator(generate_trace(cfg, seed), make_router(router), make_scaler(scaler)).run()
    return res, compute_episode_metrics(res, cfg)


def test_worker_crash_recovery_logic():
    res, m = _run("worker_failures")
    crashes = [e for e in res.events if e["kind"] == "worker_crash"]
    assert len(crashes) >= 4  # scheduled crash + correlated GPU + repeated CPU (+ background)
    assert m["worker_crashes"] >= 1
    assert not np.isnan(m["recovery_time_mean_s"])
    restarts = [e for e in res.events if e["kind"] == "worker_active" and e.get("restart")]
    assert restarts, "crashed workers must rejoin via restart"
    assert m["n_failed"] > 0 and m["success_rate"] > 0.5


def test_queue_backpressure_threshold():
    res, m = _run("traffic_burst", router="round_robin", scaler="static",
                  overrides={"request": {"max_queue_per_pool": 50}})
    assert m["n_rejected"] > 0
    assert res.timeseries["queue_total"].max() <= 3 * 50


def test_delayed_provisioning_hysteresis():
    res, m = _run("delayed_provisioning")
    spawns = [e for e in res.events if e["kind"] == "spawn"]
    assert spawns
    assert all(e["provisioning_delay_s"] > 0 for e in spawns)
    if not np.isnan(m["provisioning_delay_mean_s"]):
        assert m["provisioning_delay_mean_s"] >= 30.0  # warming alone is 30 s in this scenario
