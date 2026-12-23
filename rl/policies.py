"""Policy adapters for the cluster simulator, plus frozen PPO checkpoint inference.

Routers (per request): random, round_robin, least_loaded, cache_aware, ppo.
Scalers (per decision tick): static (no scaling), threshold, ppo.

PPO checkpoints are evaluated *frozen*: weights are extracted once from the Stable-Baselines3
zip and the deterministic action (argmax of the action logits, which is what
``model.predict(obs, deterministic=True)`` returns for Discrete / MultiDiscrete policies) is
computed in NumPy. ``tests/test_policies.py`` checks bit-for-bit action agreement with
``PPO.predict`` so that evaluation does not need torch inside worker processes.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rl.cluster_sim import ACT_NOOP, ClusterSimulator
from rl.scenarios import POOLS
from routing.policy_core import (
    CAPACITY_OBS_DIM,
    ROUTING_OBS_DIM,
    PoolSnapshot,
    ThresholdScalerConfig,
    cache_aware_choice,
    capacity_observation,
    least_loaded_choice,
    round_robin_choice,
    routing_observation,
    threshold_decision,
)


# --------------------------------------------------------------------------- checkpoints
def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class NumpyMlpPolicy:
    """Deterministic actor of an SB3 ``MlpPolicy`` (tanh hidden layers) evaluated in NumPy."""

    weights: list[tuple[np.ndarray, np.ndarray]]
    action_w: np.ndarray
    action_b: np.ndarray
    action_nvec: list[int]  # [n] for Discrete(n), nvec for MultiDiscrete
    obs_dim: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_sb3(cls, path: str | Path) -> NumpyMlpPolicy:
        from gymnasium import spaces
        from stable_baselines3 import PPO

        model = PPO.load(str(path), device="cpu")
        pol = model.policy
        layers = []
        mods: list[Any] = list(pol.mlp_extractor.policy_net)
        for mod in mods:
            name = type(mod).__name__
            if name == "Linear":
                layers.append((mod.weight.detach().cpu().numpy().astype(np.float64),
                               mod.bias.detach().cpu().numpy().astype(np.float64)))
            elif name != "Tanh":
                raise ValueError(f"unsupported layer {name} in {path}")
        if type(pol.features_extractor).__name__ != "FlattenExtractor":
            raise ValueError("only FlattenExtractor policies are supported")
        obs_shape = model.observation_space.shape
        if obs_shape is None or len(obs_shape) != 1:
            raise ValueError("only flat (1-D) observation spaces are supported")
        aspace = model.action_space
        if isinstance(aspace, spaces.Discrete):
            nvec = [int(aspace.n)]
        elif isinstance(aspace, spaces.MultiDiscrete):
            nvec = [int(x) for x in aspace.nvec]
        else:
            raise ValueError(f"unsupported action space {aspace}")
        meta = checkpoint_metadata(path, model)
        action_net: Any = pol.action_net
        return cls(
            weights=layers,
            action_w=action_net.weight.detach().cpu().numpy().astype(np.float64),
            action_b=action_net.bias.detach().cpu().numpy().astype(np.float64),
            action_nvec=nvec,
            obs_dim=int(obs_shape[0]),
            metadata=meta,
        )

    def logits(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).astype(np.float64)
        for w, b in self.weights:
            x = np.tanh(w @ x + b)
        return self.action_w @ x + self.action_b

    def act(self, obs: np.ndarray) -> list[int]:
        z = self.logits(obs)
        out = []
        i = 0
        for n in self.action_nvec:
            out.append(int(np.argmax(z[i:i + n])))
            i += n
        return out


def checkpoint_metadata(path: str | Path, model: Any | None = None) -> dict[str, Any]:
    """Hash and provenance of a checkpoint; reads an optional ``<name>.meta.json`` sidecar."""
    path = Path(path)
    meta: dict[str, Any] = {"path": path.as_posix(), "sha256": sha256_file(path)}
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if "_stable_baselines3_version" in names:
            meta["sb3_version"] = z.read("_stable_baselines3_version").decode().strip()
        if "system_info.txt" in names:
            meta["system_info"] = z.read("system_info.txt").decode(errors="replace").strip()
    if model is not None:
        meta["observation_shape"] = list(model.observation_space.shape)
        meta["action_space"] = str(model.action_space)
        meta["num_timesteps"] = int(model.num_timesteps)
    sidecar = path.with_suffix(".meta.json")
    if sidecar.exists():
        meta["training"] = json.loads(sidecar.read_text(encoding="utf-8"))
    else:
        meta["training"] = {"training_seed": None, "note": "not recorded when this checkpoint was trained"}
    return meta


# --------------------------------------------------------------------------- routers
def _snapshots(sim: ClusterSimulator, req: int, now: float) -> list[PoolSnapshot]:
    m = int(sim.req_model[req])
    out = []
    for p in sim.eligible_pools(now):
        busy, slots = sim.pool_load(p, now)
        out.append(PoolSnapshot(index=p, queue_depth=sim.queue_len(p), busy=busy, slots=slots,
                                warm=sim.pool_warm(p, m, now)))
    return out


class RandomRouter:
    name = "random"

    def reset(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def choose(self, sim: ClusterSimulator, req: int, now: float) -> int:
        elig = sim.eligible_pools(now)
        return int(elig[int(self.rng.integers(len(elig)))]) if elig else 0


class RoundRobinRouter:
    name = "round_robin"

    def reset(self, rng: np.random.Generator) -> None:
        self.counter = 0

    def choose(self, sim: ClusterSimulator, req: int, now: float) -> int:
        choice = round_robin_choice(_snapshots(sim, req, now), self.counter)
        self.counter += 1
        return choice


class LeastLoadedRouter:
    name = "least_loaded"

    def reset(self, rng: np.random.Generator) -> None:
        pass

    def choose(self, sim: ClusterSimulator, req: int, now: float) -> int:
        return least_loaded_choice(_snapshots(sim, req, now))


class CacheAwareRouter:
    name = "cache_aware"

    def __init__(self, spill_ratio: float = 1.0):
        self.spill_ratio = spill_ratio

    def reset(self, rng: np.random.Generator) -> None:
        pass

    def choose(self, sim: ClusterSimulator, req: int, now: float) -> int:
        return cache_aware_choice(_snapshots(sim, req, now), self.spill_ratio)


def routing_obs_from_sim(sim: ClusterSimulator, req: int, now: float) -> np.ndarray:
    m = int(sim.req_model[req])
    q, loads, warm = [], [], []
    for p in range(len(POOLS)):
        busy, slots = sim.pool_load(p, now)
        q.append(sim.queue_len(p))
        loads.append(busy / slots if slots > 0 else 0.0)
        warm.append(sim.pool_warm(p, m, now))
    return routing_observation(float(sim.req_cx[req]), m, q, loads, warm)


class PPORouter:
    """Frozen PPO routing policy (models/ppo_v2.zip). Exploration disabled for evaluation.

    If the chosen pool is not eligible, the simulator falls back to a uniformly random eligible
    pool, matching ``routing/rl_router.py`` ("PPO overridden (safety fallback)").
    """

    name = "ppo"

    def __init__(self, policy: NumpyMlpPolicy):
        if policy.obs_dim != ROUTING_OBS_DIM or policy.action_nvec != [3]:
            raise ValueError("routing checkpoint must have 14-dim observations and Discrete(3) actions")
        self.policy = policy

    def reset(self, rng: np.random.Generator) -> None:
        pass

    def choose(self, sim: ClusterSimulator, req: int, now: float) -> int:
        return self.policy.act(routing_obs_from_sim(sim, req, now))[0]


# --------------------------------------------------------------------------- scalers
class StaticScaler:
    name = "static"

    def reset(self, rng: np.random.Generator) -> None:
        pass

    def decide(self, sim: ClusterSimulator, now: float) -> list[int]:
        return [ACT_NOOP] * len(POOLS)


def _capacity_view(sim: ClusterSimulator, now: float) -> tuple[list[int], list[int], list[int]]:
    active = [len(sim.visible_active(p, now)) for p in range(len(POOLS))]
    pending = [len(sim.pending_workers(p)) for p in range(len(POOLS))]
    queue = [sim.queue_len(p) for p in range(len(POOLS))]
    return active, pending, queue


class ThresholdScaler:
    name = "threshold"

    def __init__(self, cfg: ThresholdScalerConfig | None = None):
        self.cfg = cfg or ThresholdScalerConfig()

    def reset(self, rng: np.random.Generator) -> None:
        self.above = [0, 0, 0]
        self.below = [0, 0, 0]

    def decide(self, sim: ClusterSimulator, now: float) -> list[int]:
        active, pending, queue = _capacity_view(sim, now)
        out = []
        for p in range(len(POOLS)):
            busy, slots = sim.pool_load(p, now)
            util = (busy + queue[p]) / slots if slots > 0 else (1.0 if queue[p] else 0.0)
            self.above[p] = self.above[p] + 1 if util > self.cfg.scale_up_utilization else 0
            self.below[p] = self.below[p] + 1 if util < self.cfg.scale_down_utilization else 0
            act = threshold_decision(util, active[p], pending[p], self.above[p], self.below[p], queue[p], self.cfg)
            if act != ACT_NOOP:
                self.above[p] = 0
                self.below[p] = 0
            out.append(act)
        return out


class PPOScaler:
    """Frozen PPO capacity policy (models/ppo_capacity_v1.zip), acting every decision tick."""

    name = "ppo"

    def __init__(self, policy: NumpyMlpPolicy):
        if policy.obs_dim != CAPACITY_OBS_DIM or policy.action_nvec != [3, 3, 3]:
            raise ValueError("capacity checkpoint must have 15-dim observations and MultiDiscrete([3,3,3])")
        self.policy = policy

    def reset(self, rng: np.random.Generator) -> None:
        pass

    def decide(self, sim: ClusterSimulator, now: float) -> list[int]:
        active, pending, queue = _capacity_view(sim, now)
        return self.policy.act(capacity_observation(active, pending, queue))


# --------------------------------------------------------------------------- registry
ROUTERS = ("random", "round_robin", "least_loaded", "cache_aware", "ppo")
SCALERS = ("static", "threshold", "ppo")


def make_router(name: str, ppo_policy: NumpyMlpPolicy | None = None, **kw: Any):
    if name == "random":
        return RandomRouter()
    if name == "round_robin":
        return RoundRobinRouter()
    if name == "least_loaded":
        return LeastLoadedRouter()
    if name == "cache_aware":
        return CacheAwareRouter(**kw)
    if name == "ppo":
        if ppo_policy is None:
            raise ValueError("ppo router requires a routing checkpoint")
        return PPORouter(ppo_policy)
    raise ValueError(f"unknown router {name}")


def make_scaler(name: str, ppo_policy: NumpyMlpPolicy | None = None, **kw: Any):
    if name == "static":
        return StaticScaler()
    if name == "threshold":
        return ThresholdScaler(ThresholdScalerConfig(**kw) if kw else None)
    if name == "ppo":
        if ppo_policy is None:
            raise ValueError("ppo scaler requires a capacity checkpoint")
        return PPOScaler(ppo_policy)
    raise ValueError(f"unknown scaler {name}")
