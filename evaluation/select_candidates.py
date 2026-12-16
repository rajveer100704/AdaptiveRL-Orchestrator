"""Apply the pre-registered candidate selection rule to a validation experiment.

    python -m evaluation.select_candidates --experiment candidates_validation

The rule is fixed in configs/experiments/candidates_validation.yaml (written before any candidate
was evaluated):

* capacity strategies (least-loaded router, PPO scaler): lowest mean objective
  ``J = cost_total + 0.05 * (n_offered - n_success)`` over all families and seeds; ties -> lower p95.
* routing strategies (PPO router, threshold scaler): highest mean success_rate; ties (< 0.1 pp)
  -> lower mean p95.

Writes ``benchmarks/results/aggregated/<experiment>/selection.json`` and prints the ranking.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
LOSS_WEIGHT = 0.05  # cost units per lost request; same trade-off as the capacity training reward


def candidate_strategies(cfg: dict) -> set[str]:
    """Strategies that use a candidate checkpoint (an explicit non-default checkpoint key).

    Only these can be selected; originals (default ``routing``/``capacity`` keys) are reported as
    references. (The first version of this script also ranked the originals; the pre-registered rule
    selects "one candidate per kind", so that was a bug in the script, fixed before any decision.)
    """
    return {n for n, sp in cfg["strategies"].items()
            if sp.get("routing_checkpoint", "routing") != "routing"
            or sp.get("capacity_checkpoint", "capacity") != "capacity"}


def guardrail_table(df: pd.DataFrame, strategy: str, reference: str) -> dict:
    """Existing regression guardrails (rl.pipeline), per scenario, candidate vs reference means."""
    from rl.pipeline import GATED_METRICS, Guardrails, evaluate_guardrails

    out = {}
    for scen, g in df.groupby("scenario"):
        a = g[g.strategy == reference][list(GATED_METRICS)].mean().to_dict()
        c = g[g.strategy == strategy][list(GATED_METRICS)].mean().to_dict()
        checks = evaluate_guardrails(a, c, Guardrails())
        out[scen] = {"passed": all(x["passed"] for x in checks),
                     "failed": [f"{x['check']} {x['detail']}" for x in checks if not x["passed"]]}
    return {"reference": reference, "passed_all": all(v["passed"] for v in out.values()), "per_scenario": out}


def rank(df: pd.DataFrame, candidates: set[str] | None = None) -> dict:
    df = df.copy()
    df["objective_J"] = df["cost_total"] + LOSS_WEIGHT * (df["n_offered"] - df["n_success"])
    per = (df.groupby("strategy")
           .agg(router=("router", "first"), scaler=("scaler", "first"), episodes=("seed", "size"),
                objective_J=("objective_J", "mean"), success_rate=("success_rate", "mean"),
                latency_p95_s=("latency_p95_s", "mean"), cost_total=("cost_total", "mean"))
           .reset_index())
    cap = per[(per.router == "least_loaded") & (per.scaler == "ppo")].sort_values(["objective_J", "latency_p95_s"])
    rt = per[(per.router == "ppo") & (per.scaler == "threshold")].copy()
    rt["success_bucket"] = (rt.success_rate * 1000).round()  # 0.1 pp ties
    rt = rt.sort_values(["success_bucket", "latency_p95_s"], ascending=[False, True]).drop(columns="success_bucket")
    base = per[(per.router == "least_loaded") & (per.scaler == "threshold")]
    pool = candidates if candidates is not None else set(per.strategy)
    cap_c, rt_c = cap[cap.strategy.isin(pool)], rt[rt.strategy.isin(pool)]
    return {
        "rule": "capacity: min mean(cost_total + 0.05*lost), tie -> p95; routing: max mean success_rate "
                "(0.1 pp ties) -> p95",
        "capacity_ranking": cap.round(5).to_dict(orient="records"),
        "routing_ranking": rt.round(5).to_dict(orient="records"),
        "baseline_ll_threshold": base.round(5).to_dict(orient="records"),
        "candidates": sorted(pool),
        "selected_capacity": cap_c.iloc[0]["strategy"] if len(cap_c) else None,
        "selected_routing": rt_c.iloc[0]["strategy"] if len(rt_c) else None,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", default="candidates_validation")
    ap.add_argument("--results-root", default=str(ROOT / "benchmarks" / "results"))
    a = ap.parse_args(argv)
    d = Path(a.results_root) / "aggregated" / a.experiment
    df = pd.read_csv(d / "episodes.csv")
    cfg = yaml.safe_load((ROOT / "configs" / "experiments" / f"{a.experiment}.yaml").read_text(encoding="utf-8"))
    res = rank(df, candidate_strategies(cfg))
    active = {"capacity": "ll_ppo_capacity", "routing": "ppo_threshold"}
    res["guardrails"] = {}
    for kind, key in (("capacity", "capacity_ranking"), ("routing", "routing_ranking")):
        for row in res[key]:
            sname = row["strategy"]
            if sname in res["candidates"]:
                res["guardrails"][sname] = {"vs_active": guardrail_table(df, sname, active[kind]),
                                            "vs_ll_threshold": guardrail_table(df, sname, "ll_threshold")}
    (d / "selection.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    cols = ["strategy", "episodes", "objective_J", "success_rate", "latency_p95_s", "cost_total"]
    for k in ("baseline_ll_threshold", "capacity_ranking", "routing_ranking"):
        print(f"\n{k}")
        print(pd.DataFrame(res[k])[cols].to_string(index=False))
    for sname, g in res["guardrails"].items():
        for ref in ("vs_active", "vs_ll_threshold"):
            fails = [f"{sc}: {f}" for sc, v in g[ref]["per_scenario"].items() for f in v["failed"]]
            print(f"\n{sname} {ref} ({g[ref]['reference']}): {'PASS' if g[ref]['passed_all'] else 'FAIL'}")
            for f in fails:
                print("   -", f)
    print(f"\nselected_capacity={res['selected_capacity']} selected_routing={res['selected_routing']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
