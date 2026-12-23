"""Why did the capacity critics not learn? Measurements in the capacity *training* environment.

    python -m rl.capacity_diagnostics --episodes 16 --out benchmarks/results/reports/capacity_diagnostics

For each policy (uniform random, and the Phase 2 capacity candidates) this rolls out
``rl.sim_env.ClusterCapacityEnv`` on the randomized training-scenario distribution and reports:

* reward scale and the share of each reward component (cost, lost requests, slow requests);
* discounted returns-to-go with the training discount (gamma = 0.99) and their spread;
* explained variance of the candidate's own trained critic on these returns;
* held-out R^2 of a linear value fit on the observation, and on the observation plus time-to-go
  (``t / T`` and the remaining discounted horizon). The observation contains no time feature, while
  episodes end at a fixed ``duration`` (``done=True``), so a large gap between the two fits means the
  value is not predictable from the observation alone;
* whether spawn actions change capacity (spawn actions issued vs spawns executed vs blocked).

All numbers come from the simulator; seeds for the training-scenario draws are listed in the output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from rl.cluster_sim import ACT_SPAWN, ACT_TERMINATE
from rl.sim_env import ClusterCapacityEnv

REPO = Path(__file__).resolve().parent.parent
GAMMA = 0.99
CANDIDATES = {"capacity_sim_s21": "models/candidates/capacity_sim_s21.zip",
              "capacity_sim_s22": "models/candidates/capacity_sim_s22.zip"}


def returns_to_go(rewards: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    g = np.zeros(len(rewards), dtype=np.float64)
    acc = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        acc = rewards[i] + gamma * acc
        g[i] = acc
    return g


def explained_variance(pred: np.ndarray, target: np.ndarray) -> float:
    var = float(np.var(target))
    return float("nan") if var == 0 else 1.0 - float(np.var(target - pred)) / var


def heldout_r2(x: np.ndarray, y: np.ndarray, episode: np.ndarray) -> float:
    """Least-squares fit on even episodes, R^2 on odd episodes."""
    tr, te = episode % 2 == 0, episode % 2 == 1
    if not tr.any() or not te.any():
        return float("nan")  # needs at least two episodes
    xa = np.hstack([x, np.ones((len(x), 1))])
    coef, *_ = np.linalg.lstsq(xa[tr], y[tr], rcond=None)
    pred = xa[te] @ coef
    ss_res = float(np.sum((y[te] - pred) ** 2))
    ss_tot = float(np.sum((y[te] - y[te].mean()) ** 2))
    return float("nan") if ss_tot == 0 else 1.0 - ss_res / ss_tot


def rollout(act: Callable[[np.ndarray], list[int]], episodes: int, seed0: int) -> dict[str, np.ndarray]:
    rows: dict[str, list] = {k: [] for k in ("obs", "reward", "cost", "lost", "slow", "t", "episode",
                                             "spawn_actions", "term_actions")}
    counters = {"spawns": 0, "spawns_blocked": 0, "terminations": 0}
    for e in range(episodes):
        env = ClusterCapacityEnv()
        obs, _ = env.reset(seed=seed0 + e)
        done = False
        while not done:
            a = [int(x) for x in act(obs)]
            t = env.t
            nobs, r, done, _, info = env.step(a)
            rows["obs"].append(obs)
            rows["reward"].append(r)
            rows["cost"].append(info["cost"])
            rows["lost"].append(info["lost"])
            rows["slow"].append(info["slow"])
            rows["t"].append(t)
            rows["episode"].append(e)
            rows["spawn_actions"].append(sum(x == ACT_SPAWN for x in a))
            rows["term_actions"].append(sum(x == ACT_TERMINATE for x in a))
            obs = nobs
        for k in counters:
            counters[k] += int(env.sim.counters.get(k, 0))
        rows.setdefault("duration", []).append(env.sim.duration)
    out = {k: np.asarray(v) for k, v in rows.items()}
    out["counters"] = counters  # type: ignore[assignment]
    return out


def analyse(d: dict[str, Any], critic: Callable[[np.ndarray], np.ndarray] | None, k: int) -> dict[str, Any]:
    ep = d["episode"]
    g = np.concatenate([returns_to_go(d["reward"][ep == e]) for e in np.unique(ep)])
    T = int(d["duration"][0])
    steps_left = (T - d["t"]) / k
    horizon = (1 - GAMMA ** steps_left) / (1 - GAMMA)
    x_obs = d["obs"].astype(np.float64)
    x_time = np.hstack([x_obs, (d["t"] / T)[:, None], horizon[:, None]])
    cost, lost_term, slow_term = d["cost"], 0.05 * d["lost"], 0.01 * d["slow"]
    tot = cost.sum() + lost_term.sum() + slow_term.sum()
    res = {
        "steps": int(len(g)), "episodes": int(len(np.unique(ep))), "duration_s": T,
        "reward_per_step_mean": round(float(d["reward"].mean()), 4),
        "reward_per_step_std": round(float(d["reward"].std()), 4),
        "reward_share": {"cost": round(float(cost.sum() / tot), 4), "lost": round(float(lost_term.sum() / tot), 4),
                         "slow": round(float(slow_term.sum() / tot), 4)},
        "episode_return_mean": round(float(np.mean([d["reward"][ep == e].sum() for e in np.unique(ep)])), 2),
        "return_to_go_mean": round(float(g.mean()), 2), "return_to_go_std": round(float(g.std()), 2),
        "r2_linear_obs_only_heldout": round(heldout_r2(x_obs, g, ep), 4),
        "r2_linear_obs_plus_time_heldout": round(heldout_r2(x_time, g, ep), 4),
        "r2_time_only_heldout": round(heldout_r2(x_time[:, -2:], g, ep), 4),
        "spawn_actions_issued": int(d["spawn_actions"].sum()), "terminate_actions_issued": int(d["term_actions"].sum()),
        **{f"sim_{kk}": v for kk, v in d["counters"].items()},
    }
    if critic is not None:
        res["trained_critic_explained_variance"] = round(explained_variance(critic(x_obs.astype(np.float32)), g), 4)
        res["trained_critic_value_mean"] = round(float(critic(x_obs.astype(np.float32)).mean()), 2)
    return res


def load_candidate(path: Path):
    import torch
    from stable_baselines3 import PPO

    model = PPO.load(str(path), device="cpu")

    def act(obs):
        a, _ = model.predict(obs, deterministic=True)
        return list(a)

    def critic(x):
        with torch.no_grad():
            return model.policy.predict_values(torch.as_tensor(x)).cpu().numpy().ravel()

    return act, critic


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--seed0", type=int, default=5000, help="training-scenario draw seeds seed0..seed0+episodes-1")
    ap.add_argument("--out", default="benchmarks/results/reports/capacity_diagnostics")
    a = ap.parse_args(argv)
    k = ClusterCapacityEnv().k
    results: dict[str, Any] = {}
    rng = np.random.default_rng(0)
    results["uniform_random"] = analyse(rollout(lambda o: list(rng.integers(0, 3, size=3)), a.episodes, a.seed0),
                                        None, k)
    for name, rel in CANDIDATES.items():
        if (REPO / rel).exists():
            act, critic = load_candidate(REPO / rel)
            results[name] = analyse(rollout(act, a.episodes, a.seed0), critic, k)
    import stable_baselines3
    import torch

    meta = {"simulated": True, "env": "rl.sim_env.ClusterCapacityEnv (training distribution)", "gamma": GAMMA,
            "decision_interval_s": k, "episodes": a.episodes, "scenario_seeds": [a.seed0, a.seed0 + a.episodes - 1],
            "torch": torch.__version__, "stable_baselines3": stable_baselines3.__version__}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"meta": meta, "policies": results}, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
