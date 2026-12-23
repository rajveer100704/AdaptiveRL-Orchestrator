"""Decision-level routing diagnostics on registered scenarios (simulated, ``cluster-sim-v1``).

    python -m rl.routing_diagnostics --seeds 1000-1009 --out benchmarks/results/reports/routing_decisions

Runs each router with the threshold scaler on the four evaluation families, wraps it in
``RoutingDecisionRecorder`` and writes:

* ``summary.json``: per router and scenario, the chosen-pool shares, mean action probabilities
  (PPO only), fallback counts split into "policy chose an ineligible pool" and "no eligible pool",
  ineligibility reasons, chosen -> effective transitions and outcome counts;
* ``fallback_decisions.jsonl``: full records of decisions where the policy chose an ineligible pool
  (capped per router).

Defaults use the validation seeds 1000-1009, which were already used for candidate selection; this
tool does not select anything and does not touch test (2000-2019) or regression (3000-3009) seeds.
"""

from __future__ import annotations

import argparse
import json
import platform
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from rl.cluster_sim import POOLS, ClusterSimulator
from rl.decision_log import RoutingDecisionRecorder
from rl.policies import NumpyMlpPolicy, PPORouter, checkpoint_metadata, make_router, make_scaler
from rl.scenarios import generate_trace, load_scenario

REPO = Path(__file__).resolve().parent.parent
FAMILIES = ["normal_nonstationary", "traffic_burst", "worker_failures", "delayed_provisioning"]
ROUTERS = {
    "least_loaded": None,
    "ppo_v2": "models/ppo_v2.zip",
    "routing_sim_s11": "models/candidates/routing_sim_s11.zip",
    "routing_sim_s12": "models/candidates/routing_sim_s12.zip",
    "routing_sim_s13": "models/candidates/routing_sim_s13.zip",
}


def build_router(name: str):
    path = ROUTERS[name]
    if path is None:
        return make_router(name), None
    pol = NumpyMlpPolicy.from_sb3(REPO / path)
    if pol.obs_dim == 20:
        from rl.sim_env import PPORouterV2

        return PPORouterV2(pol), checkpoint_metadata(REPO / path)["sha256"]
    return PPORouter(pol), checkpoint_metadata(REPO / path)["sha256"]


def parse_seeds(s: str) -> list[int]:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def run(routers: list[str], scenarios: list[str], seeds: list[int], scaler: str, jsonl_cap: int):
    summary: dict[str, Any] = {}
    fallback_records: list[dict[str, Any]] = []
    for rname in routers:
        per_router: dict[str, Any] = {}
        kept = 0
        for scen in scenarios:
            agg: dict[str, Any] = defaultdict(Counter)
            probs_sum = np.zeros(len(POOLS))
            n_probs = 0
            totals: Counter[str] = Counter()
            for seed in seeds:
                router, sha = build_router(rname)
                rec = RoutingDecisionRecorder(router, max_records=10**7)
                cfg = load_scenario(scen)
                sim = ClusterSimulator(generate_trace(cfg, seed), rec, make_scaler(scaler))
                sim.run()
                s = rec.finalize(sim)
                totals["decisions"] += s["decisions"]
                totals["router_fallbacks"] += s["router_fallbacks_counter"]
                totals["fallbacks_policy_chose_ineligible"] += s["fallbacks_policy_chose_ineligible"]
                totals["fallbacks_no_eligible_pool"] += s["fallbacks_no_eligible_pool"]
                for k, v in s["recorded_ineligibility_reasons"].items():
                    agg["ineligibility_reasons"][k] += v
                for k, v in s["recorded_chosen_to_effective"].items():
                    agg["chosen_to_effective"][k] += v
                for r in rec.records:
                    agg["chosen"][r["chosen"]] += 1
                    agg["effective"][r["effective"]] += 1
                    agg["status"][r["status"]] += 1
                    if not r["chosen_eligible"]:
                        agg["status_after_fallback"][r["status"]] += 1
                    if "action_probs" in r:
                        probs_sum += [r["action_probs"][p] for p in POOLS]
                        n_probs += 1
                    if not r["chosen_eligible"] and kept < jsonl_cap:
                        fallback_records.append({"router": rname, "scenario": scen, "seed": seed, **r})
                        kept += 1
            n = max(1, totals["decisions"])
            per_router[scen] = {
                "seeds": seeds,
                **dict(totals),
                "chosen_share": {p: round(agg["chosen"][p] / n, 4) for p in POOLS},
                "effective_share": {p: round(agg["effective"][p] / n, 4) for p in POOLS},
                "mean_action_probs": ({p: round(float(probs_sum[i] / n_probs), 4) for i, p in enumerate(POOLS)}
                                      if n_probs else None),
                **{k: dict(v) for k, v in agg.items() if k not in ("chosen", "effective")},
            }
        summary[rname] = {"checkpoint_sha256": build_router(rname)[1], "scenarios": per_router}
    return summary, fallback_records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--routers", default=",".join(ROUTERS))
    ap.add_argument("--scenarios", default=",".join(FAMILIES))
    ap.add_argument("--seeds", default="1000-1009")
    ap.add_argument("--scaler", default="threshold")
    ap.add_argument("--jsonl-cap", type=int, default=2000, help="max fallback records per router")
    ap.add_argument("--out", default="benchmarks/results/reports/routing_decisions")
    a = ap.parse_args(argv)
    routers, scenarios, seeds = a.routers.split(","), a.scenarios.split(","), parse_seeds(a.seeds)
    summary, fb = run(routers, scenarios, seeds, a.scaler, a.jsonl_cap)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import numpy
    import stable_baselines3
    import torch

    meta = {"simulated": True, "simulator": "cluster-sim-v1", "scaler": a.scaler, "seeds": seeds,
            "scenarios": scenarios, "python": platform.python_version(), "numpy": numpy.__version__,
            "torch": torch.__version__, "stable_baselines3": stable_baselines3.__version__,
            "reward_components_note": "training-definition reward with realised latency (diagnostic only)"}
    (out / "summary.json").write_text(json.dumps({"meta": meta, "routers": summary}, indent=2) + "\n",
                                      encoding="utf-8")
    with open(out / "fallback_decisions.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in fb:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {out / 'summary.json'} and {len(fb)} fallback records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
