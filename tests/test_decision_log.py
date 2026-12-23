"""Routing decision recorder: no behavioural change, exact fallback accounting, bounded output."""

from pathlib import Path

import numpy as np
import pytest

from evaluation.metrics import compute_episode_metrics
from rl.cluster_sim import ACT_NOOP, ACT_TERMINATE, POOLS, ClusterSimulator
from rl.decision_log import RoutingDecisionRecorder, ineligibility_reason
from rl.policies import NumpyMlpPolicy, PPORouter, make_router, make_scaler
from rl.scenarios import generate_trace, load_scenario
from rl.sim_env import PPORouterV2

ROOT = Path(__file__).resolve().parent.parent
V2_CKPT = ROOT / "models" / "candidates" / "routing_sim_s13.zip"
V1_CKPT = ROOT / "models" / "ppo_v2.zip"


def _router(kind):
    if kind == "least_loaded":
        return make_router("least_loaded")
    if kind == "ppo_v1":
        return PPORouter(NumpyMlpPolicy.from_sb3(V1_CKPT))
    if not V2_CKPT.exists():
        pytest.skip("routing candidate checkpoint not present")
    return PPORouterV2(NumpyMlpPolicy.from_sb3(V2_CKPT))


def _run(router, scen="worker_failures", seed=1000, scaler="threshold"):
    cfg = load_scenario(scen)
    sim = ClusterSimulator(generate_trace(cfg, seed), router, make_scaler(scaler))
    res = sim.run()
    return sim, res, compute_episode_metrics(res, cfg)


@pytest.mark.parametrize("kind", ["least_loaded", "ppo_v1", "ppo_v2"])
def test_recorder_does_not_change_the_episode(kind):
    _, res_a, m_a = _run(_router(kind))
    sim_b, res_b, m_b = _run(RoutingDecisionRecorder(_router(kind)))
    assert m_a.keys() == m_b.keys()
    for k in m_a:
        a, b = m_a[k], m_b[k]
        assert (a == b) or (isinstance(a, float) and np.isnan(a) and np.isnan(b)), k
    assert np.array_equal(res_a.status, res_b.status)


@pytest.mark.parametrize("kind", ["least_loaded", "ppo_v1", "ppo_v2"])
def test_fallback_accounting_reconciles_with_simulator_counter(kind):
    rec = RoutingDecisionRecorder(_router(kind), max_records=10**7)
    sim, _, _ = _run(rec)
    s = rec.finalize(sim)
    assert s["router_fallbacks_counter"] == sim.counters["router_fallbacks"]
    assert s["fallbacks_policy_chose_ineligible"] + s["fallbacks_no_eligible_pool"] == s["router_fallbacks_counter"]
    assert s["fallbacks_no_eligible_pool"] >= 0
    assert s["records_dropped"] == 0 and s["records"] == s["decisions"]
    for r in rec.records:
        if r["chosen_eligible"]:
            assert r["effective"] == r["chosen"] and not r["fallback"]
        else:
            # simulator replaced the choice with an eligible pool
            assert r["fallback"] and r["effective"] in r["eligible"] and r["effective"] != r["chosen"]
            assert r["ineligibility_reason"]
    assert sum(not r["chosen_eligible"] for r in rec.records) == s["fallbacks_policy_chose_ineligible"]


class _AlwaysGpu:
    name = "always_gpu"

    def reset(self, rng):
        pass

    def choose(self, sim, req, now):
        return 1


class _TerminateGpuAtZero:
    name = "terminate_gpu"

    def reset(self, rng):
        pass

    def decide(self, sim, now):
        return [ACT_NOOP, ACT_TERMINATE, ACT_NOOP] if now == 0 else [ACT_NOOP] * 3


def test_forced_fallbacks_are_attributed_to_the_missing_pool():
    cfg = load_scenario("reference_lifecycle", {"duration_s": 120, "warmup_s": 0})
    rec = RoutingDecisionRecorder(_AlwaysGpu(), max_records=10**6)
    sim = ClusterSimulator(generate_trace(cfg, 0), rec, _TerminateGpuAtZero())
    sim.run()
    s = rec.finalize(sim)
    assert s["fallbacks_policy_chose_ineligible"] > 0
    assert set(s["recorded_ineligibility_reasons"]) <= {"only_draining", "no_workers"}
    for r in rec.records:
        if not r["chosen_eligible"]:
            assert "gpu" not in r["eligible"] and r["effective"] in r["eligible"]
    assert POOLS[1] == "gpu"


def test_ineligibility_reason_classification():
    assert ineligibility_reason({}) == "no_workers"
    assert ineligibility_reason({"pending": 1}) == "only_provisioning_or_warming"
    assert ineligibility_reason({"failed_detected": 1}) == "crashed_detected"
    assert ineligibility_reason({"failed_detected": 1, "pending": 1}) == "crashed_detected_replacement_pending"
    assert ineligibility_reason({"active_stale_hb": 1}) == "active_heartbeat_stale"
    assert ineligibility_reason({"draining": 2}) == "only_draining"


def test_ppo_probabilities_and_observation_match_the_decision():
    rec = RoutingDecisionRecorder(_router("ppo_v2"), max_records=3000)
    sim, _, _ = _run(rec)
    rec.finalize(sim)
    assert rec.records
    for r in rec.records:
        probs = r["action_probs"]
        assert abs(sum(probs.values()) - 1.0) < 1e-5
        assert max(probs, key=probs.get) == r["chosen"]  # deterministic policy = argmax
        # observation v2: eligibility flag at index 5 * pool, computed at the same instant as _route
        flags = [r["obs"][5 * p] == 1.0 for p in range(len(POOLS))]
        assert flags == [POOLS[p] in r["eligible"] for p in range(len(POOLS))]


def test_records_are_bounded_but_aggregates_count_everything():
    rec = RoutingDecisionRecorder(_router("least_loaded"), max_records=50)
    sim, _, _ = _run(rec, scen="traffic_burst")
    s = rec.finalize(sim)
    assert s["records"] == 50
    assert s["decisions"] == 50 + s["records_dropped"] > 50
