"""PPO failure investigation: measurements behind docs/ppo_investigation.md.

Run::

    python -m rl.diagnostics            # writes benchmarks/results/reports/ppo_investigation/diagnostics.json

Everything here is measured, not assumed: environment rollouts with fixed seeds, the frozen
checkpoints' action probabilities (softmax of the policy logits, computed by the NumPy
re-implementation that is bit-identical to SB3), and observation statistics in the training
environments versus the evaluation simulator.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from rl.capacity_environment import CapacitySimulationEnv
from rl.cluster_sim import ACT_NOOP, ClusterSimulator
from rl.environment import InferenceSimulationEnv
from rl.policies import (
    LeastLoadedRouter,
    NumpyMlpPolicy,
    PPORouter,
    StaticScaler,
    _capacity_view,
    routing_obs_from_sim,
)
from rl.scenarios import generate_trace, load_scenario
from routing.policy_core import capacity_observation

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "benchmarks" / "results" / "reports" / "ppo_investigation"
POOLS = ("cpu", "gpu", "quantized")
ROUTING_FEATURES = (["complexity"] + [f"model_{i}" for i in range(4)] + [f"queue_{p}" for p in POOLS]
                    + [f"load_{p}" for p in POOLS] + [f"warm_{p}" for p in POOLS])


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


def head_probs(policy: NumpyMlpPolicy, obs: np.ndarray) -> list[np.ndarray]:
    z = policy.logits(obs)
    out, i = [], 0
    for n in policy.action_nvec:
        out.append(softmax(z[i:i + n]))
        i += n
    return out


def entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def pct(a: np.ndarray) -> dict[str, float]:
    a = np.asarray(a, dtype=float)
    return {"min": float(a.min()), "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max())}


# --------------------------------------------------------------------------- routing
def routing_env_rollouts(policy: NumpyMlpPolicy, seeds: range, max_steps: int = 1000) -> dict[str, Any]:
    """Returns and reward components per fixed policy in the routing training env."""
    policies = {"always_cpu": lambda o, r: 0, "always_gpu": lambda o, r: 1, "always_quantized": lambda o, r: 2,
                "random": lambda o, r: int(r.integers(3)), "ppo_v2": lambda o, r: policy.act(o)[0]}
    out: dict[str, Any] = {}
    visited: list[np.ndarray] = []
    for name, pol in policies.items():
        rets = {"storm": [], "no_storm": []}
        comp = {"latency": 0.0, "cost": 0.0, "cold_starts": 0.0, "failures": 0.0, "processed": 0.0}
        steps = 0
        for s in seeds:
            env = InferenceSimulationEnv(max_steps=max_steps)
            obs, info = env.reset(seed=s)
            rng = np.random.default_rng(s)
            ret, done = 0.0, False
            while not done:
                if name == "ppo_v2":
                    visited.append(obs)
                a = pol(obs, rng)
                obs, r, done, _, inf = env.step(a)
                ret += r
                steps += 1
                comp["latency"] += env.alpha * inf["avg_latency_s"]
                comp["cost"] += env.zeta * inf["avg_cost"]
                comp["cold_starts"] += env.eta * inf["cold_starts"]
                comp["failures"] += env.gamma * inf["failures"]
                comp["processed"] += inf["processed"]
            rets["storm" if info["failure_storm"] else "no_storm"].append(ret)
        out[name] = {
            "mean_return_no_storm": float(np.mean(rets["no_storm"])) if rets["no_storm"] else None,
            "mean_return_storm": float(np.mean(rets["storm"])) if rets["storm"] else None,
            "episodes_storm": len(rets["storm"]), "episodes_no_storm": len(rets["no_storm"]),
            "mean_penalty_per_step": {k: v / steps for k, v in comp.items() if k != "processed"},
            "requests_processed_per_step": comp["processed"] / steps,
        }
    v = np.array(visited)
    probs = np.array([head_probs(policy, o)[0] for o in v])
    out["training_obs_coverage"] = {f: pct(v[:, i]) for i, f in enumerate(ROUTING_FEATURES) if i >= 5}
    out["ppo_v2_on_training_obs"] = {
        "n_obs": int(len(v)), "mean_action_prob": probs.mean(axis=0).round(4).tolist(),
        "argmax_share": np.bincount(probs.argmax(axis=1), minlength=3).astype(float).__truediv__(len(v)).round(4).tolist(),
        "mean_entropy_nats": float(np.mean([entropy(p) for p in probs])), "max_entropy_nats": float(np.log(3)),
    }
    return out


class _RecordingRouter:
    """Delegates to another router and records the routing observation the PPO policy would see."""

    name = "recording"

    def __init__(self, inner):
        self.inner = inner
        self.obs: list[np.ndarray] = []

    def reset(self, rng):
        self.inner.reset(rng)

    def choose(self, sim, req, now):
        self.obs.append(routing_obs_from_sim(sim, req, now))
        return self.inner.choose(sim, req, now)


def routing_sim_obs(policy: NumpyMlpPolicy, scenario: str, seeds: range) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, inner in (("least_loaded_static", LeastLoadedRouter()), ("ppo_static", PPORouter(policy))):
        obs: list[np.ndarray] = []
        for s in seeds:
            rec = _RecordingRouter(inner)
            ClusterSimulator(generate_trace(load_scenario(scenario), s), rec, StaticScaler()).run()
            obs.extend(rec.obs)
        v = np.array(obs)
        probs = np.array([head_probs(policy, o)[0] for o in v])
        out[label] = {
            "n_obs": int(len(v)),
            "coverage": {f: pct(v[:, i]) for i, f in enumerate(ROUTING_FEATURES) if i >= 5},
            "ppo_v2_mean_action_prob": probs.mean(axis=0).round(4).tolist(),
            "ppo_v2_argmax_share": (np.bincount(probs.argmax(axis=1), minlength=3) / len(v)).round(4).tolist(),
            "ppo_v2_mean_entropy_nats": float(np.mean([entropy(p) for p in probs])),
        }
    return out


def routing_sensitivity(policy: NumpyMlpPolicy) -> dict[str, Any]:
    """P(GPU) as GPU congestion grows while CPU/quantized stay idle and warm (all else typical)."""
    grid = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
    rows = []
    for model in range(4):
        for q in grid:
            for load in (0.0, 1.0):
                one_hot = [0.0] * 4
                one_hot[model] = 1.0
                obs = np.array([0.5] + one_hot + [0.0, q, 0.0] + [0.0, load, 0.0] + [1.0, 1.0, 1.0], dtype=np.float32)
                p = head_probs(policy, obs)[0]
                rows.append({"model": model, "queue_gpu": q, "load_gpu": load, "p": p.round(4).tolist(),
                             "argmax": int(p.argmax())})
    return {"rows": rows, "argmax_gpu_share": float(np.mean([r["argmax"] == 1 for r in rows]))}


# --------------------------------------------------------------------------- capacity
def capacity_env_rollout(policy_fn, max_steps: int = 600) -> dict[str, Any]:
    env = CapacitySimulationEnv(max_steps=max_steps)
    obs, _ = env.reset(seed=0)
    ret = cost = timeouts = 0.0
    spawns = terms = 0
    actions = []
    workers_t = []
    done = False
    t = 0
    while not done:
        a = policy_fn(obs, t)
        actions.append(list(a))
        obs, r, done, _, info = env.step(np.array(a))
        ret += r
        cost += info["cost"]
        timeouts += info["timeouts"]
        spawns += info["spawns"]
        terms += info["terminations"]
        workers_t.append([len(env.workers[p]) for p in range(3)])
        t += 1
    return {"return": ret, "cost": cost, "timeouts": timeouts, "spawns": spawns, "terminations": terms,
            "workers_end": workers_t[-1], "workers_max": np.max(workers_t, axis=0).tolist(),
            "first_actions": actions[:3]}


def target_policy(targets: tuple[int, int, int]):
    def fn(obs, t):
        act = []
        for p in range(3):
            total = round(obs[5 * p] * 10) + round(obs[5 * p + 3] * 10)
            act.append(2 if total < targets[p] else 1)
        return act
    return fn


def capacity_investigation(policy: NumpyMlpPolicy) -> dict[str, Any]:
    out: dict[str, Any] = {}
    out["ppo_capacity_v1_in_training_env"] = capacity_env_rollout(lambda o, t: policy.act(o))
    out["noop_in_training_env"] = capacity_env_rollout(lambda o, t: [1, 1, 1])
    grid = {}
    for k in itertools.product(range(0, 11, 1), range(0, 4), range(0, 4)):
        grid[k] = capacity_env_rollout(target_policy(k))["return"]
    best = max(grid, key=grid.get)
    out["static_target_grid"] = {
        "best_targets_cpu_gpu_quantized": list(best), "best_return": grid[best],
        "return_at_max_10_10_10": capacity_env_rollout(target_policy((10, 10, 10)))["return"],
        "return_by_cpu_target_with_best_gpu_q": {c: grid[(c, best[1], best[2])] for c in range(11)},
    }
    out["best_static_detail"] = capacity_env_rollout(target_policy(best))
    # Entropy / action probabilities along its own trajectory and on the simulator's start state
    env = CapacitySimulationEnv()
    obs, _ = env.reset(seed=0)
    ent, first = [], []
    for t in range(600):
        ps = head_probs(policy, obs)
        ent.append([entropy(p) for p in ps])
        if t < 2:
            first.append([p.round(4).tolist() for p in ps])
        obs, *_ = env.step(np.array(policy.act(obs)))
    out["policy_entropy_training_env"] = {"mean_per_head_nats": np.mean(ent, axis=0).round(4).tolist(),
                                          "max_nats": float(np.log(3)), "probs_t0_t1": first}
    init_env = CapacitySimulationEnv().reset(seed=0)[0]
    init_sim = capacity_observation([1, 1, 1], [0, 0, 0], [0, 0, 0])
    out["initial_state"] = {
        "training_env_obs": init_env.round(3).tolist(), "simulator_obs": init_sim.round(3).tolist(),
        "action_training_env": policy.act(init_env), "action_simulator": policy.act(init_sim),
        "probs_simulator": [p.round(4).tolist() for p in head_probs(policy, init_sim)],
    }
    # Sim trajectory: the action stream and entropy under evaluation conditions
    trace = generate_trace(load_scenario("normal_nonstationary"), 0)
    sim = ClusterSimulator(trace, LeastLoadedRouter(), StaticScaler())
    acts, ents = [], []
    for t in range(sim.horizon):
        if t < sim.duration:
            a, p_, q = _capacity_view(sim, float(t))
            o = capacity_observation(a, p_, q)
            acts.append(policy.act(o))
            ents.append([entropy(p) for p in head_probs(policy, o)])
            sim.step_tick(t, capacity_actions=acts[-1])
        else:
            sim.step_tick(t, capacity_actions=[ACT_NOOP] * 3)
    acts_a = np.array(acts)
    out["simulator_normal_seed0"] = {
        "action_share_per_pool": {POOLS[p]: (np.bincount(acts_a[:, p], minlength=3) / len(acts_a)).round(4).tolist()
                                  for p in range(3)},
        "mean_entropy_per_head_nats": np.mean(ents, axis=0).round(4).tolist(),
    }
    # Feature skew: utilisation definition (training env) vs live extractor, on one sim tick
    out["reward_scale"] = {"timeout_penalty_per_request": 5.0, "cpu_worker_cost_per_s": 0.01,
                           "cpu_worker_seconds_per_timeout": 5.0 / 0.01, "spawn_cost": 1.0}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--routing", default="models/ppo_v2.zip")
    ap.add_argument("--capacity", default="models/ppo_capacity_v1.zip")
    ap.add_argument("--out", default=str(OUT_DIR / "diagnostics.json"))
    args = ap.parse_args(argv)
    rpol = NumpyMlpPolicy.from_sb3(REPO / args.routing)
    cpol = NumpyMlpPolicy.from_sb3(REPO / args.capacity)
    res = {
        "checkpoints": {"routing": rpol.metadata["sha256"], "capacity": cpol.metadata["sha256"]},
        "routing_env": routing_env_rollouts(rpol, range(20)),
        "routing_sim": routing_sim_obs(rpol, "traffic_burst", range(3)),
        "routing_sensitivity": routing_sensitivity(rpol),
        "capacity": capacity_investigation(cpol),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                   encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
