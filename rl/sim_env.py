"""Gymnasium training environments on the evaluation simulator (``cluster-sim-v1``).

Why these exist (see docs/ppo_investigation.md): the original training environments differ
from the evaluation simulator in ways that made the shipped checkpoints degenerate. The routing
env never builds a queue, so every congestion feature is constant 0. The capacity env has a
deterministic traffic profile and a different utilisation definition. Training here removes the
train/eval mismatch: the same request-level queues, lifecycle, failures and heartbeat
visibility are used for training and for evaluation.

Observations ("v2") use only quantities that the live stack can also observe (queue backlog from
Redis consumer-group lag + pending, worker states from the registry, busy/max slots from
heartbeats, warm models from heartbeats, request arrival counts).

* ``ClusterCapacityEnv``: one step = one capacity decision every ``decision_interval_s`` seconds
  (default 5 s, like the live autoscaler); routing is least-loaded. Reward per step:
  ``-(modeled cost) - lost_weight * lost requests - slo_weight * successes slower than slo_s``.
* ``ClusterRoutingEnv``: one step = one request routing decision; capacity is controlled by
  the threshold autoscaler or kept static (sampled per episode). The reward is immediate: the
  request's latency as predicted by replaying the chosen pool's FIFO queue on the simulator's
  current worker state (exact unless a crash, stall or new worker intervenes before the request
  starts), a timeout/rejection penalty, and a quality penalty for degraded pools.

Training scenarios are drawn from a randomized generator (``sample_training_scenario``) that is
disjoint from the evaluation families in ``configs/scenarios`` (different rates, burst times,
failure schedules and provisioning delays), and training seeds come from a separate range.
"""

from __future__ import annotations

import copy
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rl.cluster_sim import (
    ACT_NOOP,
    ST_FAILED_CRASH,
    ST_REJECTED,
    ST_SUCCESS,
    ST_TIMEOUT_LATE,
    ST_TIMEOUT_QUEUE,
    ClusterSimulator,
)
from rl.scenarios import MODEL_ORDER, POOLS, generate_trace, load_scenario

SIM_ENV_VERSION = "sim-env-v2.0"
OBS_VERSION = "v2"
ROUTING_OBS_V2_DIM = 5 * len(POOLS) + len(MODEL_ORDER) + 1  # 20
CAPACITY_OBS_V2_DIM = 6 * len(POOLS) + 2  # 20
LOST = (ST_FAILED_CRASH, ST_TIMEOUT_QUEUE, ST_TIMEOUT_LATE, ST_REJECTED)


# --------------------------------------------------------------------------- observations
def routing_obs_v2(sim: ClusterSimulator, req: int, now: float) -> np.ndarray:
    """Per pool: [eligible, backlog per slot / 10, busy share, model warm, slots / 40] + model one-hot + complexity."""
    m = int(sim.req_model[req])
    elig = set(sim.eligible_pools(now))
    feats: list[float] = []
    for p in range(len(POOLS)):
        busy, slots = sim.pool_load(p, now)
        q = sim.queue_len(p)
        feats += [1.0 if p in elig else 0.0,
                  min(1.0, q / max(1, slots) / 10.0),
                  busy / slots if slots else 0.0,
                  1.0 if sim.pool_warm(p, m, now) else 0.0,
                  min(1.0, slots / 40.0)]
    one_hot = [0.0] * len(MODEL_ORDER)
    one_hot[m] = 1.0
    return np.array(feats + one_hot + [float(sim.req_cx[req])], dtype=np.float32)


def capacity_obs_v2(sim: ClusterSimulator, now: float, rate5: float, rate30: float) -> np.ndarray:
    """Per pool: [active/10, pending/10, backlog/(active slots+1)/10, busy share, queue/1000, cooldown ready]
    + [arrival rate 5 s / 100, arrival rate 30 s / 100]."""
    feats: list[float] = []
    cooldown = float(sim.lc["spawn_cooldown_s"])
    for p in range(len(POOLS)):
        active = len(sim.visible_active(p, now))
        pending = len(sim.pending_workers(p))
        busy, slots = sim.pool_load(p, now)
        q = sim.queue_len(p)
        feats += [min(1.0, active / 10.0), min(1.0, pending / 10.0), min(1.0, q / (slots + 1) / 10.0),
                  busy / slots if slots else 0.0, min(1.0, q / 1000.0),
                  1.0 if now - sim.last_spawn[p] >= cooldown else 0.0]
    return np.array(feats + [min(1.0, rate5 / 100.0), min(1.0, rate30 / 100.0)], dtype=np.float32)


# --------------------------------------------------------------------------- training scenarios
def sample_training_scenario(rng: np.random.Generator, index: int) -> dict:
    """A randomized scenario that is not one of the evaluation families."""
    cfg = copy.deepcopy(load_scenario("reference_lifecycle"))
    cfg["name"] = f"train_{index}"
    cfg["family"] = "training"
    profile: list[dict[str, Any]] = []
    if rng.random() < 0.7:
        profile.append({"type": "sinusoid", "amplitude": float(rng.uniform(0.05, 0.4)),
                        "period_s": float(rng.uniform(120, 420)), "phase_s": float(rng.uniform(0, 300))})
    if rng.random() < 0.5:
        s = float(rng.uniform(60, 350))
        profile.append({"type": "ramp", "start_s": s, "end_s": s + float(rng.uniform(60, 220)),
                        "to_multiplier": float(rng.uniform(0.5, 2.2))})
    for _ in range(int(rng.integers(0, 4))):
        profile.append({"type": "burst", "start_s": float(rng.uniform(70, 560)),
                        "duration_s": float(rng.uniform(8, 100)), "multiplier": float(rng.uniform(1.5, 4.5))})
    if rng.random() < 0.25:
        profile.append({"type": "drop", "start_s": float(rng.uniform(100, 500)),
                        "duration_s": float(rng.uniform(20, 80)), "multiplier": float(rng.uniform(0.2, 0.6))})
    cfg["workload"]["base_rate"] = float(rng.uniform(12, 42))
    cfg["workload"]["rate_profile"] = profile
    pop = rng.dirichlet([5.0, 3.0, 1.0, 1.0])
    cfg["workload"]["popularity"] = {m: float(x) for m, x in zip(MODEL_ORDER, pop, strict=True)}
    cfg["workload"]["popularity"][MODEL_ORDER[-1]] = 1.0 - sum(float(x) for x in pop[:-1])
    cfg["workload"].pop("popularity_shifts", None)
    events = []
    for _ in range(int(rng.integers(0, 4))):
        kind = str(rng.choice(["crash", "stall", "correlated_crash"]))
        ev: dict[str, Any] = {"type": kind, "at_s": float(rng.uniform(80, 560)), "pool": str(rng.choice(POOLS))}
        if kind == "stall":
            ev["duration_s"] = float(rng.uniform(10, 60))
            ev["count"] = 1
        elif kind == "correlated_crash":
            ev["fraction"] = float(rng.uniform(0.3, 1.0))
        else:
            ev["count"] = 1
        events.append(ev)
    cfg["failures"]["events"] = events
    cfg["failures"]["random_crash_rate_per_worker_hour"] = float(rng.choice([0.0, 0.0, 2.0, 6.0]))
    cfg["failures"]["restart_delay_s"] = float(rng.uniform(5, 30))
    if rng.random() < 0.4:
        cfg["lifecycle"]["provisioning_s"] = {"dist": "lognormal", "median": float(rng.uniform(35, 90)),
                                              "sigma": 0.5, "max": 400}
        cfg["lifecycle"]["warming_s"] = float(rng.uniform(10, 35))
    cfg["lifecycle"]["provisioning_failure_probability"] = float(rng.choice([0.0, 0.0, 0.1, 0.2]))
    return cfg


class _ScenarioSource:
    """Training: a fresh randomized scenario per episode. Validation: fixed scenarios and seeds."""

    def __init__(self, scenarios: list[str] | None, seeds: list[int] | None):
        self.scenarios = scenarios
        self.seeds = seeds
        self.k = 0

    def next(self, rng: np.random.Generator):
        if self.scenarios is None:
            idx = int(rng.integers(1_000_000, 2**31 - 1))
            cfg = sample_training_scenario(np.random.default_rng(idx), idx)
            return generate_trace(cfg, idx)
        assert self.seeds is not None
        scen = self.scenarios[self.k % len(self.scenarios)]
        seed = self.seeds[(self.k // len(self.scenarios)) % len(self.seeds)]
        self.k += 1
        return generate_trace(load_scenario(scen), seed)


class _StubRouter:
    name = "stub"
    action = 0

    def reset(self, rng):
        pass

    def choose(self, sim, req, now):
        return self.action


# --------------------------------------------------------------------------- capacity env
class ClusterCapacityEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, decision_interval_s: int = 5, lost_weight: float = 0.05, slo_weight: float = 0.01,
                 slo_s: float = 1.0, scenarios: list[str] | None = None, seeds: list[int] | None = None):
        super().__init__()
        self.k = int(decision_interval_s)
        self.lost_weight = lost_weight
        self.slo_weight = slo_weight
        self.slo_s = slo_s
        self.source = _ScenarioSource(scenarios, seeds)
        self.action_space = spaces.MultiDiscrete([3, 3, 3])
        self.observation_space = spaces.Box(0.0, 1.0, shape=(CAPACITY_OBS_V2_DIM,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        from rl.policies import LeastLoadedRouter, StaticScaler

        self.trace = self.source.next(self.np_random)
        self.sim = ClusterSimulator(self.trace, LeastLoadedRouter(), StaticScaler())
        self.t = 0
        self._lost = 0
        self._slow = 0
        return self._obs(), {"scenario": self.trace.scenario["name"]}

    def _obs(self) -> np.ndarray:
        r5, r30 = recent_arrival_rates(self.sim)
        return capacity_obs_v2(self.sim, float(self.t), r5, r30)

    def _outcomes(self) -> tuple[int, int]:
        st = self.sim.status
        lost = int(np.isin(st, LOST).sum())
        ok = st == ST_SUCCESS
        slow = int(np.count_nonzero(ok & ((self.sim.finish - self.sim.arrival) > self.slo_s)))
        return lost, slow

    def step(self, action):
        sim = self.sim
        cost = 0.0
        for i in range(self.k):
            if self.t >= sim.duration:
                break
            sim.step_tick(self.t, capacity_actions=[int(a) for a in action] if i == 0 else [ACT_NOOP] * 3)
            cost += sim._ts["cost"][-1]
            self.t += 1
        lost, slow = self._outcomes()
        d_lost, d_slow = lost - self._lost, slow - self._slow
        self._lost, self._slow = lost, slow
        reward = -cost - self.lost_weight * d_lost - self.slo_weight * d_slow
        done = self.t >= sim.duration
        return self._obs(), float(reward), done, False, {"cost": cost, "lost": d_lost, "slow": d_slow}


# --------------------------------------------------------------------------- routing env
def predict_latency(sim: ClusterSimulator, pool: int) -> float:
    """Latency of the request at the tail of ``pool``'s queue, replaying the simulator's FIFO
    dispatch rule on copies of the current worker state. ``inf`` = times out in the queue."""
    q = sim.queues[pool]
    ws = sim.alive_active(pool)
    if not q:
        return 0.0
    if not ws:
        return float("inf")
    free = [w.slot_free.copy() for w in ws]
    caches = [{m: ready for m, ready in w.cache.items()} for w in ws]
    pc = sim.pcfg[pool]
    base, per_cx = float(pc["base_service_s"]), float(pc["complexity_service_s"])
    fin = a = 0.0
    for r in q:
        a = float(sim.arrival[r])
        m = int(sim.req_model[r])
        best = None
        for i, w in enumerate(ws):
            j = int(np.argmin(free[i]))
            s = max(free[i][j], w.stalled_until, a)
            key = (s, 0 if m in caches[i] else 1, w.order)
            if best is None or key < best[0]:
                best = (key, i, j)
        assert best is not None
        s, i, j = best[0][0], best[1], best[2]
        if s > a + sim.timeout:
            fin = float("inf")
            continue
        ready = caches[i].get(m)
        if ready is None:
            ready = s + float(sim.model_load[m])
            caches[i][m] = ready
        fin = max(s, ready) + base + per_cx * float(sim.req_cx[r])
        free[i][j] = fin
    return fin - a


class ClusterRoutingEnv(gym.Env):
    """One step per request. Drives ClusterSimulator tick by tick exactly as ``step_tick`` does."""

    metadata = {"render_modes": []}

    def __init__(self, lost_penalty: float = 6.0, quality_weight: float = 2.0, fallback_penalty: float = 0.5,
                 scenarios: list[str] | None = None, seeds: list[int] | None = None,
                 scalers: tuple[str, ...] = ("threshold", "static")):
        super().__init__()
        self.lost_penalty = lost_penalty
        self.quality_weight = quality_weight
        self.fallback_penalty = fallback_penalty
        self.scalers = scalers
        self.source = _ScenarioSource(scenarios, seeds)
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(ROUTING_OBS_V2_DIM,), dtype=np.float32)

    # tick helpers mirror ClusterSimulator.step_tick
    def _begin_tick(self) -> None:
        sim, t = self.sim, self.t
        tf = float(t)
        sim._apply_failures(tf)
        sim._lifecycle(tf)
        if t < sim.duration and t % sim.decision_interval == 0:
            sim.apply_capacity_actions(list(sim.scaler.decide(sim, tf)), tf)
        self.n_arr = 0

    def _end_tick(self) -> None:
        sim, t = self.sim, self.t
        for p in range(len(POOLS)):
            sim._advance(p, t + 1.0)
            sim._expire_queue(p, t + 1.0)
        busy_s, completed, succeeded = sim._finalize(float(t), t + 1.0)
        sim._account(float(t), self.n_arr, busy_s, completed, succeeded)

    def _seek(self) -> bool:
        """Advance ticks until the next request is due in the current tick. False at episode end."""
        sim = self.sim
        while True:
            if sim._next_req < sim.trace.n_requests and sim.arrival[sim._next_req] < self.t + 1:
                r = sim._next_req
                a = float(sim.arrival[r])
                for p in range(len(POOLS)):
                    sim._advance(p, a)
                return True
            self._end_tick()
            self.t += 1
            if self.t >= sim.duration or sim._next_req >= sim.trace.n_requests:
                return False
            self._begin_tick()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        from rl.policies import make_scaler

        self.trace = self.source.next(self.np_random)
        scaler = self.scalers[int(self.np_random.integers(len(self.scalers)))]
        self.stub = _StubRouter()
        self.sim = ClusterSimulator(self.trace, self.stub, make_scaler(scaler))
        self.t = 0
        self._begin_tick()
        self._seek()
        r = self.sim._next_req
        return routing_obs_v2(self.sim, r, float(self.sim.arrival[r])), {"scenario": self.trace.scenario["name"],
                                                                         "scaler": scaler}

    def step(self, action):
        sim = self.sim
        r = sim._next_req
        a = float(sim.arrival[r])
        self.stub.action = int(action)
        sim._route(r)
        sim._next_req += 1
        self.n_arr += 1
        pool = int(sim.req_pool[r])
        if sim.status[r] == ST_REJECTED:
            lat = float("inf")
        else:
            lat = predict_latency(sim, pool)
        if lat > sim.timeout:
            reward = -self.lost_penalty
        else:
            reward = -lat - self.quality_weight * float(sim.pcfg[pool].get("quality_degradation", 0.0))
        if pool != int(action):
            reward -= self.fallback_penalty
        more = self._seek()
        if more:
            nr = sim._next_req
            obs = routing_obs_v2(sim, nr, float(sim.arrival[nr]))
        else:
            obs = np.zeros(ROUTING_OBS_V2_DIM, dtype=np.float32)
        return obs, float(reward), not more, False, {"pool": pool, "predicted_latency": lat, "t": a}


# --------------------------------------------------------------------------- evaluation policies (obs v2)
def recent_arrival_rates(sim: ClusterSimulator) -> tuple[float, float]:
    """Arrivals/s over the last 5 and 30 completed ticks (what ArrivalCounter sees during training)."""
    h = sim._ts["arrivals"][-30:]
    r5 = sum(h[-5:]) / max(1, min(5, len(h)))
    r30 = sum(h) / max(1, len(h))
    return float(r5), float(r30)


class PPORouterV2:
    """Frozen routing policy trained in ClusterRoutingEnv (observation v2)."""

    name = "ppo"

    def __init__(self, policy):
        if policy.obs_dim != ROUTING_OBS_V2_DIM or policy.action_nvec != [3]:
            raise ValueError("v2 routing checkpoint must have 20-dim observations and Discrete(3) actions")
        self.policy = policy

    def reset(self, rng):
        pass

    def choose(self, sim, req, now):
        return self.policy.act(routing_obs_v2(sim, req, now))[0]


class PPOScalerV2:
    """Frozen capacity policy trained in ClusterCapacityEnv (observation v2): acts every
    ``decision_interval_s`` seconds (as in training) and holds otherwise."""

    name = "ppo"

    def __init__(self, policy, decision_interval_s: int = 5):
        if policy.obs_dim != CAPACITY_OBS_V2_DIM or policy.action_nvec != [3, 3, 3]:
            raise ValueError("v2 capacity checkpoint must have 20-dim observations and MultiDiscrete([3,3,3])")
        self.policy = policy
        self.k = int(decision_interval_s)

    def reset(self, rng):
        pass

    def decide(self, sim, now):
        if int(now) % self.k:
            return [ACT_NOOP] * 3
        r5, r30 = recent_arrival_rates(sim)
        return self.policy.act(capacity_obs_v2(sim, now, r5, r30))


def obs_version(policy) -> str:
    return str((policy.metadata.get("training") or {}).get("obs_version", "v1"))
