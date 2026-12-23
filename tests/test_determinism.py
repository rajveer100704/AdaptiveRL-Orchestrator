"""Reproducibility: seeded environments, trace generation, seed isolation and simulator replay."""

import random

import numpy as np
import pytest

from evaluation.metrics import compute_episode_metrics
from rl.capacity_environment import CapacitySimulationEnv
from rl.cluster_sim import ClusterSimulator
from rl.environment import InferenceSimulationEnv
from rl.policies import make_router, make_scaler
from rl.scenarios import derive_seeds, generate_trace, load_scenario


def _rollout_routing(seed, steps=300, perturb_global=None):
    if perturb_global is not None:
        random.seed(perturb_global)
        np.random.seed(perturb_global)
    env = InferenceSimulationEnv(max_steps=steps)
    obs, info = env.reset(seed=seed)
    traj = [obs.copy()]
    rewards = []
    for t in range(steps):
        obs, r, term, trunc, _ = env.step(t % 3)
        traj.append(obs.copy())
        rewards.append(r)
        if term:
            break
    return np.array(traj), np.array(rewards), info


def test_routing_env_same_seed_reproduces_trajectory():
    a = _rollout_routing(7)
    b = _rollout_routing(7)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert a[2]["failure_storm"] == b[2]["failure_storm"]


def test_routing_env_ignores_process_global_rng():
    a = _rollout_routing(11, perturb_global=1)
    b = _rollout_routing(11, perturb_global=999)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_routing_env_different_seeds_differ():
    a = _rollout_routing(1)
    b = _rollout_routing(2)
    assert not np.array_equal(a[0], b[0])


def test_routing_env_spaces_unchanged_for_checkpoint_compatibility():
    env = InferenceSimulationEnv()
    assert env.observation_space.shape == (14,)
    assert env.action_space.n == 3


def test_capacity_env_is_deterministic_and_spaces_unchanged():
    def roll(seed):
        env = CapacitySimulationEnv(max_steps=400)
        env.reset(seed=seed)
        rng = np.random.default_rng(0)
        out = []
        for _ in range(400):
            obs, r, term, _, info = env.step(rng.integers(0, 3, size=3))
            out.append((obs.copy(), r, info["timeouts"]))
            if term:
                break
        return out

    a, b = roll(3), roll(3)
    assert all(np.array_equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(a, b, strict=True))
    env = CapacitySimulationEnv()
    assert env.observation_space.shape == (15,)
    assert list(env.action_space.nvec) == [3, 3, 3]


def test_seed_bundle_streams_are_distinct_and_stable():
    s = derive_seeds(5, "traffic_burst")
    assert len({s.workload_seed, s.failure_seed, s.provisioning_seed, s.policy_seed}) == 4
    assert s == derive_seeds(5, "traffic_burst")
    assert s.workload_seed != derive_seeds(5, "worker_failures").workload_seed
    # policy seed is scenario independent
    assert s.policy_seed == derive_seeds(5, "worker_failures").policy_seed


def test_trace_generation_is_pure_function_of_config_and_seed():
    cfg = load_scenario("worker_failures")
    a = generate_trace(cfg, 3)
    random.seed(123)
    np.random.seed(123)
    b = generate_trace(cfg, 3)
    assert a.trace_hash() == b.trace_hash()
    assert a.trace_hash() != generate_trace(cfg, 4).trace_hash()


def test_failure_config_change_does_not_change_workload_stream():
    base = load_scenario("worker_failures")
    changed = load_scenario("worker_failures", {"failures": {"random_crash_rate_per_worker_hour": 30.0}})
    a, b = generate_trace(base, 0), generate_trace(changed, 0)
    np.testing.assert_array_equal(a.arrival_s, b.arrival_s)
    np.testing.assert_array_equal(a.model_idx, b.model_idx)
    assert len(b.failure_events) > len(a.failure_events)


@pytest.mark.parametrize("router,scaler", [("random", "threshold"), ("least_loaded", "static")])
def test_simulator_replay_is_deterministic(router, scaler):
    cfg = load_scenario("traffic_burst", {"duration_s": 200, "warmup_s": 20})
    trace = generate_trace(cfg, 1)
    m1 = compute_episode_metrics(ClusterSimulator(trace, make_router(router), make_scaler(scaler)).run(), cfg)
    m2 = compute_episode_metrics(ClusterSimulator(trace, make_router(router), make_scaler(scaler)).run(), cfg)
    assert m1.keys() == m2.keys()
    for k in m1:
        assert (m1[k] == m2[k]) or (m1[k] != m1[k] and m2[k] != m2[k]), k
