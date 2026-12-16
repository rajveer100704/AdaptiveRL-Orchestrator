"""Policy regression gate: evaluate a candidate checkpoint against the active one.

Both policies are run on *identical* validation traces (same scenarios, same evaluation seeds)
in the canonical cluster simulator, with the other controller held fixed (capacity candidates
are paired with least-loaded routing; routing candidates with threshold autoscaling).

Promotion is decided by explicit guardrails on operational metrics. The training reward is
not used: a candidate that lowers latency by over-provisioning, or saves cost by dropping
requests, is rejected. Any failure to load the candidate, a space mismatch, an episode error or
a missing/NaN metric is a rejection.

Usage::

    python -m rl.pipeline --kind capacity --active models/ppo_capacity_v1.zip \
        --candidate models/ppo_capacity_candidate.zip            # dry run: report only
    python -m rl.pipeline ... --promote                          # copy on PASS, archive the old one

Nothing is ever promoted without ``--promote`` and a PASS verdict; the previous active
checkpoint is archived under ``models/archive/`` before it is replaced.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENARIOS = ("reference_lifecycle", "traffic_burst", "worker_failures", "delayed_provisioning")
REPORT_DIR = REPO_ROOT / "benchmarks" / "results" / "reports" / "regression"


def _json_safe(obj: Any) -> Any:
    """Replace NaN/inf (e.g. 'no recovery event in window') with null so the report is strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


@dataclass
class Guardrails:
    """Maximum tolerated regressions of the candidate vs the active policy (means over seeds)."""

    max_p95_increase_rel: float = 0.10
    max_p99_increase_rel: float = 0.15
    max_success_rate_drop_abs: float = 0.005
    max_throughput_drop_rel: float = 0.02
    max_cost_increase_rel: float = 0.10
    max_failure_rate_increase_abs: float = 0.005
    max_oscillation_increase_abs: float = 2.0
    max_recovery_time_increase_rel: float = 0.25


GATED_METRICS = ("latency_p95_s", "latency_p99_s", "success_rate", "successful_rps", "cost_total",
                 "request_failure_rate", "scaling_oscillations", "recovery_time_mean_s")


def _rel(cand: float, act: float) -> float:
    if act == 0:
        return 0.0 if cand == 0 else math.inf
    return (cand - act) / abs(act)


def evaluate_guardrails(active: dict[str, float], candidate: dict[str, float], g: Guardrails) -> list[dict[str, Any]]:
    """Pure decision function over mean metrics of one scenario. Returns one row per check."""
    checks = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    for m in GATED_METRICS:
        if m == "recovery_time_mean_s":
            continue  # optional: NaN when no crash happened in the window
        av, cv = active.get(m), candidate.get(m)
        if av is None or cv is None or math.isnan(float(cv)) or math.isnan(float(av)):
            add(f"{m}_present", False, f"missing or NaN metric (active={av}, candidate={cv})")
            return checks
    a, c = active, candidate
    r = _rel(c["latency_p95_s"], a["latency_p95_s"])
    add("p95_latency", r <= g.max_p95_increase_rel, f"{r:+.1%} vs limit +{g.max_p95_increase_rel:.0%}")
    r = _rel(c["latency_p99_s"], a["latency_p99_s"])
    add("p99_latency", r <= g.max_p99_increase_rel, f"{r:+.1%} vs limit +{g.max_p99_increase_rel:.0%}")
    d = c["success_rate"] - a["success_rate"]
    add("success_rate", d >= -g.max_success_rate_drop_abs, f"{d:+.4f} vs limit -{g.max_success_rate_drop_abs}")
    r = _rel(c["successful_rps"], a["successful_rps"])
    add("throughput", r >= -g.max_throughput_drop_rel, f"{r:+.1%} vs limit -{g.max_throughput_drop_rel:.0%}")
    r = _rel(c["cost_total"], a["cost_total"])
    add("cost", r <= g.max_cost_increase_rel, f"{r:+.1%} vs limit +{g.max_cost_increase_rel:.0%}")
    d = c["request_failure_rate"] - a["request_failure_rate"]
    add("failure_rate", d <= g.max_failure_rate_increase_abs, f"{d:+.4f} vs limit +{g.max_failure_rate_increase_abs}")
    d = c["scaling_oscillations"] - a["scaling_oscillations"]
    add("oscillations", d <= g.max_oscillation_increase_abs, f"{d:+.2f} vs limit +{g.max_oscillation_increase_abs}")
    ar, cr = a.get("recovery_time_mean_s"), c.get("recovery_time_mean_s")
    if ar is not None and cr is not None and not (math.isnan(ar) or math.isnan(cr)):
        r = _rel(cr, ar)
        add("recovery_time", r <= g.max_recovery_time_increase_rel, f"{r:+.1%} vs limit +{g.max_recovery_time_increase_rel:.0%}")
    return checks


def _load(kind: str, path: Path):
    from rl.policies import NumpyMlpPolicy, PPORouter, PPOScaler

    from rl.sim_env import PPORouterV2, PPOScalerV2, obs_version

    pol = NumpyMlpPolicy.from_sb3(path)
    v2 = obs_version(pol) == "v2"
    if kind == "capacity":
        (PPOScalerV2 if v2 else PPOScaler)(pol)  # validates observation/action spaces
    else:
        (PPORouterV2 if v2 else PPORouter)(pol)
    return pol


def _episodes(kind: str, policy, scenarios, seeds, overrides=None) -> dict[str, list[dict[str, float]]]:
    from evaluation.metrics import compute_episode_metrics
    from rl.cluster_sim import ClusterSimulator
    from rl.policies import make_router, make_scaler
    from rl.scenarios import generate_trace, load_scenario
    from rl.sim_env import PPORouterV2, PPOScalerV2, obs_version

    v2 = obs_version(policy) == "v2"

    out: dict[str, list[dict[str, float]]] = {}
    for scen in scenarios:
        cfg = load_scenario(scen, (overrides or {}).get(scen))
        rows = []
        for seed in seeds:
            trace = generate_trace(cfg, seed)
            if kind == "capacity":
                router = make_router("least_loaded")
                scaler = PPOScalerV2(policy) if v2 else make_scaler("ppo", policy)
            else:
                router = PPORouterV2(policy) if v2 else make_router("ppo", policy)
                scaler = make_scaler("threshold")
            res = ClusterSimulator(trace, router, scaler).run()
            rows.append(compute_episode_metrics(res, cfg))
        out[scen] = rows
    return out


def _mean(rows: list[dict[str, float]], m: str) -> float:
    vals = np.array([r[m] for r in rows], dtype=float)
    if m == "recovery_time_mean_s":
        vals = vals[~np.isnan(vals)]
        return float(vals.mean()) if vals.size else float("nan")
    return float(vals.mean()) if not np.isnan(vals).any() else float("nan")


def run_regression_pipeline(active_path: str | Path, candidate_path: str | Path, kind: str = "capacity",
                            scenarios=DEFAULT_SCENARIOS, seeds=range(5), guardrails: Guardrails | None = None,
                            scenario_overrides: dict | None = None) -> dict[str, Any]:
    """Return a decision record; ``decision`` is "PASS" only if every check passes on every scenario."""
    from rl.policies import sha256_file

    g = guardrails or Guardrails()
    seeds = list(seeds)
    record: dict[str, Any] = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "kind": kind, "active": str(active_path), "candidate": str(candidate_path),
        "scenarios": list(scenarios), "seeds": seeds, "guardrails": asdict(g),
        "decision": "REJECT", "reasons": [], "per_scenario": {},
    }
    if kind not in ("capacity", "routing"):
        record["reasons"].append(f"unknown policy kind {kind}")
        return record
    try:
        cand = _load(kind, Path(candidate_path))
        record["candidate_sha256"] = sha256_file(candidate_path)
    except Exception as exc:
        record["reasons"].append(f"candidate failed to load/validate: {type(exc).__name__}: {exc}")
        return record
    try:
        act = _load(kind, Path(active_path))
        record["active_sha256"] = sha256_file(active_path)
    except Exception as exc:
        record["reasons"].append(f"active policy failed to load ({exc}); refusing to promote without a baseline")
        return record
    try:
        a_eps = _episodes(kind, act, scenarios, seeds, scenario_overrides)
        c_eps = _episodes(kind, cand, scenarios, seeds, scenario_overrides)
    except Exception as exc:
        record["reasons"].append(f"evaluation error: {type(exc).__name__}: {exc}")
        return record
    all_ok = True
    for scen in scenarios:
        am = {m: _mean(a_eps[scen], m) for m in GATED_METRICS}
        cm = {m: _mean(c_eps[scen], m) for m in GATED_METRICS}
        checks = evaluate_guardrails(am, cm, g)
        ok = all(c["passed"] for c in checks)
        all_ok &= ok
        record["per_scenario"][scen] = {"active": am, "candidate": cm, "checks": checks, "passed": ok}
        record["reasons"] += [f"{scen}: {c['check']} {c['detail']}" for c in checks if not c["passed"]]
    record["decision"] = "PASS" if all_ok else "REJECT"
    return record


def promote(candidate: Path, active: Path, record: dict[str, Any]) -> Path:
    """Archive the active checkpoint, then replace it with the candidate. Requires a PASS record."""
    from rl.policies import sha256_file

    if record.get("decision") != "PASS":
        raise RuntimeError("refusing to promote: regression decision is not PASS")
    if record.get("candidate_sha256") != sha256_file(candidate):
        raise RuntimeError("candidate changed after evaluation; re-run the regression")
    archive = active.parent / "archive"
    archive.mkdir(exist_ok=True)
    backup = archive / f"{active.stem}-{sha256_file(active)[:16]}{active.suffix}"
    if not backup.exists():
        shutil.copy2(active, backup)
    shutil.copy2(candidate, active)
    return backup


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", choices=("capacity", "routing"), default="capacity")
    p.add_argument("--active", default="models/ppo_capacity_v1.zip")
    p.add_argument("--candidate", required=True)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed-start", type=int, default=0,
                   help="first evaluation seed; use a range disjoint from training/validation/test seeds")
    p.add_argument("--scenarios", nargs="*", default=list(DEFAULT_SCENARIOS))
    p.add_argument("--promote", action="store_true", help="replace the active checkpoint on PASS")
    args = p.parse_args(argv)
    rec = run_regression_pipeline(args.active, args.candidate, args.kind, args.scenarios,
                                  range(args.seed_start, args.seed_start + args.seeds))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = REPORT_DIR / f"regression_{args.kind}_{stamp}.json"
    if args.promote and rec["decision"] == "PASS":
        rec["promoted"] = True
        rec["archived_previous"] = str(promote(Path(args.candidate), Path(args.active), rec))
    else:
        rec["promoted"] = False
    out.write_text(json.dumps(_json_safe(rec), indent=2, default=str, allow_nan=False), encoding="utf-8")
    print(f"decision={rec['decision']} promoted={rec['promoted']} report={out}")
    for r in rec["reasons"]:
        print("  -", r)
    return 0 if rec["decision"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
