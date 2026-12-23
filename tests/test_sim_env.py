"""Training environments on the evaluation simulator (rl/sim_env.py)."""

import numpy as np
import pytest

from rl.cluster_sim import ClusterSimulator
from rl.policies import LeastLoadedRouter, StaticScaler, _snapshots
from rl.scenarios import generate_trace, load_scenario, validate_scenario
from rl.sim_env import (
    CAPACITY_OBS_V2_DIM,
    ROUTING_OBS_V2_DIM,
    ClusterCapacityEnv,
    ClusterRoutingEnv,
    PPOScalerV2,
    predict_latency,
    sample_training_scenario,
)
from routing.policy_core import least_loaded_choice


def _drive_routing_env_with_least_loaded(scen, seed):
    env = ClusterRoutingEnv(scenarios=[scen], seeds=[seed], scalers=("static",))
    env.reset(seed=0)
    done = False
    rewards = []
    while not done:
        s = env.sim
        r = s._next_req
        snaps = _snapshots(s, r, float(s.arrival[r]))
        _, rew, done, _, _ = env.step(least_loaded_choice(snaps) if snaps else 0)
        rewards.append(rew)
    while env.t < env.sim.horizon:
        env.sim.step_tick(env.t)
        env.t += 1
    return env, np.array(rewards)


@pytest.mark.parametrize("scen", ["traffic_burst", "worker_failures"])
def test_routing_env_reproduces_simulator_exactly(scen):
    """The env drives ClusterSimulator tick by tick; with the same decisions it must give the
    same per-request outcomes as ClusterSimulator.run()."""
    env, rewards = _drive_routing_env_with_least_loaded(scen, 2)
    ref = ClusterSimulator(generate_trace(load_scenario(scen), 2), LeastLoadedRouter(), StaticScaler()).run()
    got = env.sim.result()
    assert np.array_equal(ref.status, got.status)
    assert np.allclose(np.nan_to_num(ref.finish_s), np.nan_to_num(got.finish_s))
    assert len(rewards) == ref.status.size and np.all(rewards <= 0)


def test_predicted_latency_matches_realised_latency_without_failures():
    """The immediate routing reward uses predict_latency; with no failures it equals the outcome."""
    cfg = load_scenario("normal_nonstationary", {"failures": {"request_error_probability": 0.0}})
    trace = generate_trace(cfg, 4)
    env = ClusterRoutingEnv(scalers=("static",))
    env.source.scenarios = None  # replaced below
    env.trace = trace
    from rl.sim_env import _StubRouter

    env.stub = _StubRouter()
    env.sim = ClusterSimulator(trace, env.stub, StaticScaler())
    env.t = 0
    env._begin_tick()
    env._seek()
    preds = {}
    for _ in range(3000):
        s = env.sim
        r = s._next_req
        snaps = _snapshots(s, r, float(s.arrival[r]))
        _, _, done, _, info = env.step(least_loaded_choice(snaps))
        preds[r] = info["predicted_latency"]
        if done:
            break
    while env.t < env.sim.horizon:
        env.sim.step_tick(env.t)
        env.t += 1
    res = env.sim.result()
    ok = [r for r in preds if res.status[r] == 1 and np.isfinite(preds[r])]
    assert len(ok) > 2000
    err = np.array([abs((res.finish_s[r] - res.arrival_s[r]) - preds[r]) for r in ok])
    assert np.median(err) < 1e-9 and np.mean(err < 1e-6) > 0.99


def test_predict_latency_empty_pool_is_infinite():
    sim = ClusterSimulator(generate_trace(load_scenario("traffic_burst"), 0), LeastLoadedRouter(), StaticScaler())
    sim.workers = [w for w in sim.workers if w.pool != 1]
    sim.queues[1].append(0)
    assert predict_latency(sim, 1) == float("inf")


def test_capacity_env_reward_accounts_cost_and_losses():
    env = ClusterCapacityEnv(scenarios=["traffic_burst"], seeds=[1])
    obs, _ = env.reset(seed=0)
    assert obs.shape == (CAPACITY_OBS_V2_DIM,) and env.observation_space.contains(obs)
    total_cost = total_reward = 0.0
    lost = slow = 0
    done = False
    while not done:
        obs, r, done, _, info = env.step([1, 1, 1])
        total_cost += info["cost"]
        lost += info["lost"]
        slow += info["slow"]
        total_reward += r
        assert env.observation_space.contains(obs)
    assert total_reward == pytest.approx(-(total_cost + 0.05 * lost + 0.01 * slow))
    assert env.t == env.sim.duration and lost > 0  # static capacity cannot absorb the bursts


def test_training_scenarios_are_valid_and_not_evaluation_families():
    names = set()
    for i in range(50):
        cfg = sample_training_scenario(np.random.default_rng(i), i)
        validate_scenario(cfg)
        names.add(cfg["name"])
        assert cfg["family"] == "training"
    assert not names & {"normal_nonstationary", "traffic_burst", "worker_failures", "delayed_provisioning"}


def test_routing_obs_in_bounds():
    env = ClusterRoutingEnv(scalers=("threshold",))
    obs, _ = env.reset(seed=3)
    for _ in range(500):
        assert obs.shape == (ROUTING_OBS_V2_DIM,) and env.observation_space.contains(obs)
        obs, _, done, _, _ = env.step(env.action_space.sample())
        if done:
            break


def test_v2_scaler_acts_only_on_decision_ticks():
    class Fixed:
        obs_dim = CAPACITY_OBS_V2_DIM
        action_nvec = [3, 3, 3]
        metadata = {"training": {"obs_version": "v2"}}

        def act(self, obs):
            return [2, 2, 2]

    sc = PPOScalerV2(Fixed())
    sim = ClusterSimulator(generate_trace(load_scenario("traffic_burst"), 0), LeastLoadedRouter(), sc)
    assert sc.decide(sim, 0.0) == [2, 2, 2]
    assert sc.decide(sim, 3.0) == [1, 1, 1]
