"""Policy adapters, shared decision rules and checkpoint compatibility."""

from pathlib import Path

import numpy as np
import pytest

from rl.cluster_sim import ACT_NOOP, ACT_SPAWN, ACT_TERMINATE
from rl.feature_extractor import FeatureExtractor
from rl.policies import NumpyMlpPolicy, PPORouter, PPOScaler, checkpoint_metadata, make_router, make_scaler
from routing.policy_core import (
    PoolSnapshot,
    ThresholdScalerConfig,
    cache_aware_choice,
    capacity_observation,
    least_loaded_choice,
    round_robin_choice,
    routing_observation,
    threshold_decision,
)

ROOT = Path(__file__).resolve().parent.parent
ROUTING_CKPT = ROOT / "models" / "ppo_v2.zip"
CAPACITY_CKPT = ROOT / "models" / "ppo_capacity_v1.zip"
# Hashes of the pretrained checkpoints committed to the repository. If these change, a
# checkpoint file was modified: evaluation results tied to the old hash are no longer valid.
EXPECTED_SHA256 = {
    "ppo_v2.zip": "472df9cbbcd8bec1",
    "ppo_capacity_v1.zip": "96da3cc6118d320e",
    "ppo_v1.zip": "3c897eec59f4214f",
}


@pytest.fixture(scope="module")
def policies():
    return NumpyMlpPolicy.from_sb3(ROUTING_CKPT), NumpyMlpPolicy.from_sb3(CAPACITY_CKPT)


def test_pretrained_checkpoints_are_unmodified():
    for name, prefix in EXPECTED_SHA256.items():
        assert checkpoint_metadata(ROOT / "models" / name)["sha256"].startswith(prefix), name


def test_checkpoints_load_with_expected_spaces(policies):
    r, c = policies
    assert r.obs_dim == 14 and r.action_nvec == [3]
    assert c.obs_dim == 15 and c.action_nvec == [3, 3, 3]
    PPORouter(r)
    PPOScaler(c)
    with pytest.raises(ValueError):
        PPORouter(c)
    with pytest.raises(ValueError):
        PPOScaler(r)


def test_numpy_inference_matches_sb3_predict(policies):
    from stable_baselines3 import PPO

    r, c = policies
    mr = PPO.load(str(ROUTING_CKPT), device="cpu")
    mc = PPO.load(str(CAPACITY_CKPT), device="cpu")
    rng = np.random.default_rng(42)
    for _ in range(500):
        o = rng.random(14).astype(np.float32)
        assert int(mr.predict(o, deterministic=True)[0]) == r.act(o)[0]
        o = rng.random(15).astype(np.float32)
        assert [int(x) for x in mc.predict(o, deterministic=True)[0]] == c.act(o)


def test_routing_observation_matches_production_feature_extractor():
    hb = {
        "worker-cpu-1": {"active_requests": 10, "max_concurrency": 50, "loaded_models": ["model_tiny"]},
        "worker-gpu-1": {"active_requests": 5, "max_concurrency": 10, "loaded_models": []},
        "worker-quantized-1": {"active_requests": 3, "max_concurrency": 30, "loaded_models": ["model_tiny"]},
    }
    prod = FeatureExtractor().extract(0.4, "model_tiny", {"queue_cpu": 100, "queue_gpu": 0, "queue_quantized": 2000}, hb)
    ours = routing_observation(0.4, 0, [100, 0, 2000], [10 / 50, 5 / 10, 3 / 30], [True, False, True])
    np.testing.assert_allclose(prod.ravel(), ours, rtol=1e-6)


def test_capacity_observation_layout():
    obs = capacity_observation([2, 0, 1], [1, 3, 0], [100, 5, 2000])
    assert obs.shape == (15,)
    np.testing.assert_allclose(obs[:5], [0.2, 1.0, 1.0, 0.1, 0.1])
    np.testing.assert_allclose(obs[5:10], [0.0, 1.0, 0.0, 0.3, 0.005])  # no active: backlog / max(1, 0)
    assert obs.max() <= 1.0


def test_least_loaded_choice_and_tie_breaking():
    pools = [PoolSnapshot(0, 5, 1, 8), PoolSnapshot(1, 2, 4, 4), PoolSnapshot(2, 2, 1, 6)]
    assert least_loaded_choice(pools) == 2  # equal depth -> lower utilization
    assert least_loaded_choice([PoolSnapshot(0, 0, 0, 8), PoolSnapshot(1, 0, 0, 4)]) == 0
    with pytest.raises(ValueError):
        least_loaded_choice([])


def test_round_robin_choice_cycles_over_eligible_pools():
    pools = [PoolSnapshot(2, 0), PoolSnapshot(0, 0)]
    assert [round_robin_choice(pools, i) for i in range(4)] == [0, 2, 0, 2]


def test_cache_aware_prefers_warm_unless_saturated():
    cold_idle = PoolSnapshot(0, 0, 0, 8, warm=False)
    warm_busy = PoolSnapshot(1, 0, 2, 4, warm=True)
    assert cache_aware_choice([cold_idle, warm_busy]) == 1
    warm_saturated = PoolSnapshot(1, 10, 4, 4, warm=True)
    assert cache_aware_choice([cold_idle, warm_saturated]) == 0


def test_threshold_decision_rules():
    cfg = ThresholdScalerConfig(up_window_s=10, down_window_s=60, min_workers=1)
    assert threshold_decision(0.9, 2, 0, 10, 0, 50, cfg) == ACT_SPAWN
    assert threshold_decision(0.9, 2, 1, 10, 0, 50, cfg) == ACT_NOOP  # already provisioning
    assert threshold_decision(0.1, 2, 0, 0, 60, 0, cfg) == ACT_TERMINATE
    assert threshold_decision(0.1, 1, 0, 0, 60, 0, cfg) == ACT_NOOP  # min workers
    assert threshold_decision(0.0, 0, 0, 0, 0, 5, cfg) == ACT_SPAWN  # empty pool with work


def test_registry_rejects_unknown_and_missing_checkpoint():
    with pytest.raises(ValueError):
        make_router("nope")
    with pytest.raises(ValueError):
        make_scaler("ppo")
    with pytest.raises(ValueError):
        make_router("ppo")


def test_pretrained_routing_policy_is_near_constant(policies):
    """Documented finding: ppo_v2 picks the GPU pool for ~99% of observations."""
    r, _ = policies
    rng = np.random.default_rng(1)
    acts = np.array([r.act(rng.random(14).astype(np.float32))[0] for _ in range(3000)])
    assert (acts == 1).mean() > 0.95
