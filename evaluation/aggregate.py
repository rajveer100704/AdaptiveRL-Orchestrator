"""Aggregate raw episode records into tables and paired statistics.

Inputs : ``benchmarks/results/raw/<experiment>/episodes.jsonl`` (+ manifest)
Outputs: ``benchmarks/results/aggregated/<experiment>/``
    episodes.csv     one row per (scenario, strategy, seed) with every metric
    summary.csv      descriptive statistics per (scenario, strategy, metric)
    comparisons.csv  paired comparisons with bootstrap CIs, permutation p-values (Holm) and effect sizes
    pareto.csv       mean cost vs mean p95 latency per (scenario, strategy), with Pareto membership
    summary.json     machine-readable summary incl. integrity checks
Only records whose episode key matches the *current* experiment plan are used; stale records
from older code/config are counted and ignored. Missing or failed episodes are reported.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evaluation.metrics import METRIC_DEFINITIONS, METRIC_VERSION
from evaluation.runner import RESULTS_ROOT, experiment_dirs, load_experiment, plan_experiment, read_records
from evaluation.stats import describe, holm_adjust, paired_comparison, pareto_front

PRIMARY_METRICS = (
    "latency_p95_s",
    "latency_p99_s",
    "success_rate",
    "successful_rps",
    "cost_total",
    "cost_per_successful_request",
    "queue_backlog_mean",
    "scaling_oscillations",
)


def _clean(v: Any) -> Any:
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (np.floating,)):
        return _clean(float(v))
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def aggregate_experiment(config_path: str | Path, seeds: int | None = None,
                         results_root: Path = RESULTS_ROOT) -> dict[str, Any]:
    exp = load_experiment(config_path, seeds=seeds)
    plan = plan_experiment(exp)
    dirs = experiment_dirs(exp.name, results_root)
    records = read_records(dirs["raw"] / "episodes.jsonl")
    by_key: dict[str, dict] = {}
    for r in records:  # last record wins (a later successful rerun supersedes an error)
        if r["episode_key"] in set(plan["keys"].values()):
            if r.get("status") == "ok" or r["episode_key"] not in by_key:
                by_key[r["episode_key"]] = r
    expected_keys = set(plan["keys"].values())
    stale = sum(1 for r in records if r["episode_key"] not in expected_keys)

    rows = []
    missing = []
    errors = []
    trace_hashes: dict[tuple[str, int], set[str]] = defaultdict(set)
    for (scen, seed, sname), key in plan["keys"].items():
        rec = by_key.get(key)
        if rec is None:
            missing.append({"scenario": scen, "seed": seed, "strategy": sname})
            continue
        if rec.get("status") != "ok":
            errors.append({"scenario": scen, "seed": seed, "strategy": sname, "error": rec.get("error")})
            continue
        trace_hashes[(scen, seed)].add(rec["trace_hash"])
        row = {"scenario": scen, "seed": seed, "strategy": sname, "router": rec["router"], "scaler": rec["scaler"],
               "trace_hash": rec["trace_hash"], "episode_key": key}
        row.update(rec["metrics"])
        rows.append(row)
    inconsistent = {f"{k[0]}/{k[1]}": sorted(v) for k, v in trace_hashes.items() if len(v) > 1}
    if inconsistent:
        raise RuntimeError(f"strategies saw different traces for the same (scenario, seed): {inconsistent}")

    df = pd.DataFrame(rows)
    out = dirs["aggregated"]
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "episodes.csv", index=False)

    metric_names = [m for m in METRIC_DEFINITIONS if m in df.columns] if not df.empty else []
    summ_rows = []
    for (scen, sname), g in df.groupby(["scenario", "strategy"], sort=False) if not df.empty else []:
        for m in metric_names:
            d = describe(g[m].to_numpy(dtype=float))
            summ_rows.append({"scenario": scen, "strategy": sname, "metric": m, **d})
    summary = pd.DataFrame(summ_rows)
    summary.to_csv(out / "summary.csv", index=False)

    comp_rows = []
    for a, b in exp.raw.get("comparisons", []):
        for scen in exp.scenarios:
            ga = df[(df.scenario == scen) & (df.strategy == a)].set_index("seed")
            gb = df[(df.scenario == scen) & (df.strategy == b)].set_index("seed")
            seeds_all = sorted(set(exp.seeds))
            for m in metric_names:
                va = np.array([ga[m].get(s, np.nan) if not ga.empty else np.nan for s in seeds_all], dtype=float)
                vb = np.array([gb[m].get(s, np.nan) if not gb.empty else np.nan for s in seeds_all], dtype=float)
                res = paired_comparison(va, vb, seed=0)
                comp_rows.append({"scenario": scen, "a": a, "b": b, "metric": m,
                                  "direction": METRIC_DEFINITIONS[m][1], **res})
    comps = pd.DataFrame(comp_rows)
    if not comps.empty:
        comps["p_holm"] = np.nan
        for _m, idx in comps.groupby("metric").groups.items():
            comps.loc[idx, "p_holm"] = holm_adjust(comps.loc[idx, "p_value"].tolist())

        def verdict(r: pd.Series) -> str:
            if r["n_pairs"] == 0 or r["direction"] == "none" or pd.isna(r["diff_ci_low"]):
                return "not applicable"
            lo, hi = r["diff_ci_low"], r["diff_ci_high"]
            if lo <= 0 <= hi or (not pd.isna(r["p_holm"]) and r["p_holm"] >= 0.05):
                return "no clear difference"
            better = (hi < 0) if r["direction"] == "lower" else (lo > 0)
            return f"{r['a']} better" if better else f"{r['b']} better"

        comps["verdict"] = comps.apply(verdict, axis=1)
    comps.to_csv(out / "comparisons.csv", index=False)

    pareto_rows = []
    for scen in exp.scenarios:
        pts = []
        for sname in exp.strategies:
            g = df[(df.scenario == scen) & (df.strategy == sname)] if not df.empty else df
            if g.empty:
                continue
            pts.append((sname, float(g["cost_total"].mean()), float(g["latency_p95_s"].mean()),
                        float(g["success_rate"].mean())))
        front = set(pareto_front([(n, x, y) for n, x, y, _ in pts]))
        for n, x, y, sr in pts:
            pareto_rows.append({"scenario": scen, "strategy": n, "mean_cost_total": x, "mean_latency_p95_s": y,
                                "mean_success_rate": sr, "pareto_optimal": n in front})
    pareto = pd.DataFrame(pareto_rows)
    pareto.to_csv(out / "pareto.csv", index=False)

    manifest_path = dirs["raw"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    primary: dict[str, dict[str, Any]] = {}
    if not summary.empty:
        for (scen, sname), g in summary[summary.metric.isin(PRIMARY_METRICS)].groupby(["scenario", "strategy"], sort=False):
            primary.setdefault(scen, {})[sname] = {r.metric: {"mean": r["mean"], "ci": [r.ci_low, r.ci_high], "n": r.n}
                                                   for _, r in g.iterrows()}
    summary_json = {
        "experiment": exp.name,
        "metric_version": METRIC_VERSION,
        "code_fingerprint": plan["fingerprint"],
        "evaluation_seeds": exp.seeds,
        "scenarios": exp.scenarios,
        "strategies": exp.strategies,
        "checkpoints": {k: {"path": v["path"], "sha256": v["sha256"], "training": v.get("training")}
                        for k, v in plan["checkpoints"].items()},
        "integrity": {
            "expected_episodes": len(plan["keys"]),
            "ok_episodes": len(rows),
            "missing_episodes": missing,
            "error_episodes": errors,
            "stale_records_ignored": stale,
            "paired_trace_consistency": "ok",
            "raw_episodes_sha256": manifest.get("episodes_file_sha256"),
        },
        "primary_metrics": primary,
        "comparisons": comps[comps.metric.isin(PRIMARY_METRICS)].to_dict(orient="records") if not comps.empty else [],
        "pareto": pareto.to_dict(orient="records"),
    }
    (out / "summary.json").write_text(json.dumps(_clean(summary_json), indent=2), encoding="utf-8")
    print(f"[{exp.name}] aggregated {len(rows)}/{len(plan['keys'])} episodes "
          f"({len(missing)} missing, {len(errors)} errors, {stale} stale records ignored) -> {out}")
    return {"experiment": exp, "plan": plan, "episodes": df, "summary": summary, "comparisons": comps,
            "pareto": pareto, "dirs": dirs, "summary_json": summary_json, "records": by_key}
