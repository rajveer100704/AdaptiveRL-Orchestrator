"""ppo_masked: masking semantics, sampling distribution, reproducibility, and no change to existing policies."""

from pathlib import Path

import numpy as np
import pytest

from evaluation.metrics import compute_episode_metrics
from evaluation.runner import episode_key, strategy_checkpoints
from rl.cluster_sim import ClusterSimulator
from rl.decision_log import RoutingDecisionRecorder
from rl.masked_router import EMPTY_ELIGIBLE_POOL, MaskedPPORouter, masked_choice, softmax
from rl.policies import NumpyMlpPolicy, PPORouter, make_scaler
from rl.scenarios import generate_trace, load_scenario
from rl.sim_env import PPORouterV2

ROOT = Path(__file__).resolve().parent.parent
V1 = ROOT / "models" / "ppo_v2.zip"
S13 = ROOT / "models" / "candidates" / "routing_sim_s13.zip"
P = np.array([0.2, 0.7, 0.1])


# 1-5: pure masking rule -------------------------------------------------------------------------
def test_eligible_original_action_is_unchanged():
    a, un, _ = masked_choice(P, [0, 1, 2])
    assert a == un == 1
    a, un, _ = masked_choice(P, [1, 2])
    assert a == un == 1


def test_ineligible_argmax_is_masked_to_best_eligible():
    a, un, mp = masked_choice(P, [0, 2])
    assert un == 1 and a == 0
    assert np.allclose(mp, [2 / 3, 0.0, 1 / 3])
    assert masked_choice(P, [2])[0] == 2


def test_every_action_is_eligible_for_all_masks():
    rng = np.random.default_rng(0)
    masks = [[0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2]]
    for _ in range(300):
        p = rng.dirichlet([0.3, 0.3, 0.3])
        for m in masks:
            assert masked_choice(p, m)[0] in m
            assert masked_choice(p, m, deterministic=False, rng=rng)[0] in m


def test_empty_eligible_set_returns_the_simulator_default_pool():
    a, un, mp = masked_choice(P, [])
    assert a == EMPTY_ELIGIBLE_POOL == 0 and un == 1 and mp is None
    rng = np.random.default_rng(1)
    state = rng.bit_generator.state
    assert masked_choice(P, [], deterministic=False, rng=rng)[0] == 0
    assert rng.bit_generator.state == state  # no draw consumed


def test_stochastic_sampling_follows_renormalised_eligible_probabilities():
    rng = np.random.default_rng(123)
    n = 60000
    counts = np.bincount([masked_choice(P, [0, 2], deterministic=False, rng=rng)[0] for _ in range(n)], minlength=3)
    expected = np.array([2 / 3, 0.0, 1 / 3])
    assert counts[1] == 0
    # 5 standard errors
    se = np.sqrt(expected * (1 - expected) / n)
    assert np.all(np.abs(counts / n - expected) <= 5 * se + 1e-12)
    # no mask: plain sampling from P
    counts = np.bincount([masked_choice(P, [0, 1, 2], deterministic=False, rng=rng)[0] for _ in range(n)], minlength=3)
    assert np.all(np.abs(counts / n - P) <= 5 * np.sqrt(P * (1 - P) / n))


def test_draw_budget_one_uniform_per_stochastic_decision_none_otherwise():
    rng = np.random.default_rng(7)
    s0 = rng.bit_generator.state
    masked_choice(P, [0, 2])  # deterministic: no rng needed
    masked_choice(P, [1], deterministic=False, rng=rng)  # single eligible: probability 1
    assert rng.bit_generator.state == s0
    ref = np.random.default_rng(7)
    masked_choice(P, [0, 2], deterministic=False, rng=rng)
    ref.random()
    assert rng.bit_generator.state == ref.bit_generator.state


def test_stochastic_keeps_the_unmasked_sample_when_it_is_eligible():
    for seed in range(200):
        a, un, _ = masked_choice(P, [0, 1], deterministic=False, rng=np.random.default_rng(seed))
        if un in (0, 1):
            assert a == un


def test_zero_eligible_probability_mass_falls_back_to_uniform_over_eligible():
    p = np.array([0.0, 1.0, 0.0])  # all eligible mass underflowed
    a, un, mp = masked_choice(p, [0, 2])
    assert (a, un) == (0, 1) and np.allclose(mp, [0.5, 0.0, 0.5])
    rng = np.random.default_rng(5)
    picks = np.bincount([masked_choice(p, [0, 2], deterministic=False, rng=rng)[0] for _ in range(4000)], minlength=3)
    assert picks[1] == 0 and abs(picks[0] / 4000 - 0.5) < 0.05


def test_zero_probability_actions_are_never_sampled():
    rng = np.random.default_rng(11)
    p = np.array([0.0, 0.6, 0.4])
    for _ in range(5000):
        assert masked_choice(p, [0, 1, 2], deterministic=False, rng=rng)[0] != 0
        assert masked_choice(p, [0, 2], deterministic=False, rng=rng)[0] == 2  # eligible mass only on 2
    # u at the top of [0, 1): stays on the last positive-mass action
    class TopRng:
        def random(self):
            return np.nextafter(1.0, 0.0)
    assert masked_choice(np.array([0.5, 0.5, 0.0]), [0, 1, 2], deterministic=False, rng=TopRng())[0] == 1
    assert masked_choice(np.array([0.3, 0.7, 0.0]), [0, 2], deterministic=False, rng=TopRng())[0] == 0


def test_invalid_probabilities_fail_loudly():
    for bad in ([np.nan, 0.5, 0.5], [np.inf, 0.0, 0.0], [-0.1, 0.6, 0.5], [0.0, 0.0, 0.0]):
        with pytest.raises(ValueError):
            masked_choice(np.array(bad), [0, 1, 2])


def test_extreme_logits_stay_finite_and_mask_in_logit_space():
    z = np.array([1000.0, -1000.0, 0.0])
    probs = softmax(z)
    assert np.all(np.isfinite(probs)) and abs(probs.sum() - 1) < 1e-12
    assert probs[1] == 0.0 and probs[2] == 0.0  # both eligible probabilities underflow
    # probabilities alone: documented uniform fallback, lowest index
    assert masked_choice(probs, [1, 2])[0] == 1
    # with logits (what the router passes): the far more likely eligible action wins
    a, un, mp = masked_choice(probs, [1, 2], logits=z)
    assert (a, un) == (2, 0) and mp[2] == 1.0 and mp[1] == 0.0
    rng = np.random.default_rng(0)
    assert all(masked_choice(probs, [1, 2], deterministic=False, rng=rng, logits=z)[0] == 2 for _ in range(200))


def test_logit_space_renormalisation_equals_probability_renormalisation():
    rng = np.random.default_rng(3)
    for _ in range(200):
        z = rng.normal(0, 3, size=3)
        p = softmax(z)
        for m in ([0, 1], [0, 2], [1, 2], [0, 1, 2]):
            a1, u1, mp1 = masked_choice(p, m)
            a2, u2, mp2 = masked_choice(p, m, logits=z)
            assert (a1, u1) == (a2, u2) and np.allclose(mp1, mp2, atol=1e-12)


# 6-8: router on real checkpoints ----------------------------------------------------------------
def _run(router, scen="worker_failures", seed=1000):
    cfg = load_scenario(scen)
    sim = ClusterSimulator(generate_trace(cfg, seed), router, make_scaler("threshold"))
    res = sim.run()
    return sim, res, compute_episode_metrics(res, cfg)


def test_existing_checkpoints_load_and_masked_router_accepts_both_observation_versions():
    v1, v2 = NumpyMlpPolicy.from_sb3(V1), NumpyMlpPolicy.from_sb3(S13)
    assert MaskedPPORouter(v1).obs_version == "v1"
    assert MaskedPPORouter(v2).obs_version == "v2"
    PPORouter(v1)  # existing classes still accept their checkpoints
    PPORouterV2(v2)
    with pytest.raises(ValueError):
        MaskedPPORouter(NumpyMlpPolicy.from_sb3(ROOT / "models" / "candidates" / "capacity_sim_s22.zip"))


def test_masked_router_never_triggers_a_simulator_fallback_and_is_reproducible():
    pol = NumpyMlpPolicy.from_sb3(S13)
    sim_a, res_a, m_a = _run(MaskedPPORouter(pol))
    sim_b, res_b, m_b = _run(MaskedPPORouter(pol))
    assert sim_a.counters["router_fallbacks"] == 0
    assert np.array_equal(res_a.status, res_b.status) and np.array_equal(res_a.pool, res_b.pool)
    assert {k: v for k, v in m_a.items() if v == v} == {k: v for k, v in m_b.items() if v == v}


def test_stochastic_masked_router_is_reproducible_per_episode_seed():
    pol = NumpyMlpPolicy.from_sb3(S13)
    _, ra, _ = _run(MaskedPPORouter(pol, deterministic=False), scen="traffic_burst", seed=1001)
    _, rb, _ = _run(MaskedPPORouter(pol, deterministic=False), scen="traffic_burst", seed=1001)
    assert np.array_equal(ra.pool, rb.pool) and np.array_equal(ra.status, rb.status)


def test_masked_equals_unmasked_when_no_pool_is_ever_ineligible():
    """normal_nonstationary has no failures: s13 never chose an ineligible pool there (diagnostics),
    so masking must reproduce the unmasked episode exactly."""
    pol = NumpyMlpPolicy.from_sb3(S13)
    _, r_un, m_un = _run(PPORouterV2(pol), scen="normal_nonstationary")
    sim_m, r_m, m_m = _run(MaskedPPORouter(pol), scen="normal_nonstationary")
    assert np.array_equal(r_un.pool, r_m.pool) and np.array_equal(r_un.status, r_m.status)
    assert sim_m.counters["router_fallbacks"] == 0


def test_masked_decisions_only_differ_where_the_policy_chose_an_ineligible_pool():
    pol = NumpyMlpPolicy.from_sb3(S13)
    rec = RoutingDecisionRecorder(MaskedPPORouter(pol), max_records=10**7)
    sim, _, _ = _run(rec)
    s = rec.finalize(sim)
    assert s["router_fallbacks_counter"] == 0 and s["fallbacks_policy_chose_ineligible"] == 0
    assert s["recorded_masked_decisions"] > 0
    for r in rec.records:
        assert r["chosen"] in r["eligible"] and r["effective"] == r["chosen"]
        assert r["masked"] == (r["unmasked_choice"] not in r["eligible"])
        probs = r["action_probs"]  # unmasked policy probabilities stay observable
        assert max(probs, key=probs.get) == r["unmasked_choice"]
        if r["masked"]:
            elig = {p: probs[p] for p in r["eligible"]}
            assert r["chosen"] == max(elig, key=elig.get)


def test_wrapper_does_not_mutate_the_observation():
    pol = NumpyMlpPolicy.from_sb3(S13)
    seen = []
    orig = pol.logits

    def spy(obs):
        seen.append((obs, obs.copy()))
        return orig(obs)

    pol.logits = spy
    router = MaskedPPORouter(pol)
    cfg = load_scenario("worker_failures", {"duration_s": 200})
    ClusterSimulator(generate_trace(cfg, 3), router, make_scaler("threshold")).run()
    assert seen
    for obs, copy in seen:
        assert np.array_equal(obs, copy)
    probs = router.last_decision["probs"]
    assert abs(probs.sum() - 1) < 1e-9 and np.allclose(probs, softmax(orig(seen[-1][1])))


# 9: existing behaviour and cache keys unchanged --------------------------------------------------
def test_existing_strategies_keep_their_episode_keys_and_masked_strategies_get_their_own():
    spec = {"router": "ppo", "scaler": "threshold"}
    hashes = {"routing": "abc"}
    k1 = episode_key("fp", "sh", 1, "s", spec, hashes)
    masked = {"router": "ppo_masked", "scaler": "threshold"}
    assert strategy_checkpoints(masked) == ["routing"]
    assert episode_key("fp", "sh", 1, "s", masked, hashes) != k1
    # the key of a plain ppo strategy contains no masked-router component
    import evaluation.runner as runner

    orig = runner.masked_router_code_hash
    runner.masked_router_code_hash = lambda: "changed"
    try:
        assert episode_key("fp", "sh", 1, "s", spec, hashes) == k1
    finally:
        runner.masked_router_code_hash = orig


# exact recorder equality for the masked router ---------------------------------------------------
def _nan_equal(a, b) -> bool:
    """Exact equality where NaN equals NaN (and only NaN); no tolerance."""
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys() and all(
            _nan_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_nan_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return bool(a == b) and type(a) is type(b)


def test_nan_equal_helper_is_strict():
    assert _nan_equal({"x": float("nan"), "y": 1.0}, {"x": float("nan"), "y": 1.0})
    assert not _nan_equal({"x": float("nan")}, {"x": 0.0})
    assert not _nan_equal({"x": 1.0}, {"x": 1.0, "z": 2.0})  # a missing key is a difference, not ignored
    assert not _nan_equal(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
    assert _nan_equal(np.array([1.0, np.nan]), np.array([1.0, np.nan]))
    assert not _nan_equal(1.0, 1.0 + 1e-15)


@pytest.mark.parametrize("scaler", ["static", "threshold"])
def test_recorder_does_not_change_masked_router_episodes(scaler):
    """MaskedPPORouter alone vs the same router inside RoutingDecisionRecorder: identical
    checkpoint, scenario, trace seed, initial topology and scaler must give bit-identical episodes."""
    pol = NumpyMlpPolicy.from_sb3(S13)
    cfg = load_scenario("worker_failures")
    trace_seed = 1000

    plain = ClusterSimulator(generate_trace(cfg, trace_seed), MaskedPPORouter(pol), make_scaler(scaler))
    res_a = plain.run()
    rec = RoutingDecisionRecorder(MaskedPPORouter(pol), max_records=10**7)
    wrapped = ClusterSimulator(generate_trace(cfg, trace_seed), rec, make_scaler(scaler))
    res_b = wrapped.run()

    # per-request outcomes and timings
    for f in ("arrival_s", "model_idx", "status", "pool", "start_s", "finish_s", "cold"):
        assert _nan_equal(getattr(res_a, f), getattr(res_b, f)), f
    # 1 Hz time series (queues, utilisation, cost per tick), events, worker lifecycles, counters, cost
    assert res_a.timeseries.keys() == res_b.timeseries.keys()
    for k in res_a.timeseries:
        assert _nan_equal(np.asarray(res_a.timeseries[k]), np.asarray(res_b.timeseries[k])), k
    assert _nan_equal(res_a.events, res_b.events)
    assert _nan_equal(res_a.workers, res_b.workers)
    assert _nan_equal(res_a.counters, res_b.counters)
    assert _nan_equal(res_a.cost, res_b.cost) and _nan_equal(res_a.cost_by_pool, res_b.cost_by_pool)
    # every reported metric, NaN-aware, same key set (no optional metric silently skipped)
    m_a, m_b = compute_episode_metrics(res_a, cfg), compute_episode_metrics(res_b, cfg)
    assert m_a.keys() == m_b.keys()
    for k in m_a:
        assert _nan_equal(m_a[k], m_b[k]), k
    # the scenario must actually exercise masking, otherwise the test proves nothing
    s = rec.finalize(wrapped)
    assert s["recorded_masked_decisions"] > 0 and s["router_fallbacks_counter"] == 0
    assert res_a.counters["router_fallbacks"] == 0
    for key in ("success_rate", "successful_rps", "cost_total", "queue_backlog_mean", "util_gpu_pool",
                "latency_p95_s"):
        assert key in m_a
