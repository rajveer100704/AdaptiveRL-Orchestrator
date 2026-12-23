"""Experiment runner: scenarios x strategies x evaluation seeds on the cluster simulator.

Design
------
* One task per (scenario, evaluation seed). The task generates the scenario trace once and
  replays it for every strategy that still needs to run, so all strategies in a paired
  comparison see an identical workload, failure schedule and provisioning sequence.
* Every episode has an *episode key*: a SHA-256 over everything that determines its result
  (code fingerprint of the simulation modules, resolved scenario config, evaluation seed,
  strategy spec, checkpoint hashes, simulator/metric versions). A cached record is reused only
  if its key matches and its stored trace hash equals the regenerated trace's hash. Stale
  records are ignored (never deleted), so ``raw/<experiment>/episodes.jsonl`` is append-only.
* Runs are resumable: interrupting and re-running continues with the missing episodes.
* Failed episodes are recorded with ``status: "error"`` and the traceback; aggregation reports
  them as missing instead of silently dropping them.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
import traceback
import uuid
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import yaml

from evaluation.metrics import METRIC_VERSION, compute_episode_metrics, downsample_timeseries, latency_histogram
from rl.cluster_sim import SIM_VERSION, ClusterSimulator
from rl.policies import NumpyMlpPolicy, checkpoint_metadata, make_router, make_scaler
from rl.masked_router import MaskedPPORouter
from rl.sim_env import PPORouterV2, PPOScalerV2, obs_version
from rl.scenarios import TRACE_VERSION, canonical_json, generate_trace, load_scenario, scenario_hash, sha256_text

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = REPO_ROOT / "benchmarks" / "results"
RECORD_SCHEMA_VERSION = "episode-record-v1"

# Files whose content determines simulation results. Changing any of them invalidates caches.
FINGERPRINT_FILES = (
    "rl/scenarios.py",
    "rl/cluster_sim.py",
    "rl/policies.py",
    "routing/policy_core.py",
    "evaluation/metrics.py",
)
REPORTED_PACKAGES = ("numpy", "gymnasium", "stable-baselines3", "torch", "pyyaml", "matplotlib", "pandas")


# --------------------------------------------------------------------------- provenance
def code_fingerprint() -> str:
    h = hashlib.sha256()
    for rel in FINGERPRINT_FILES:
        h.update(rel.encode())
        h.update((REPO_ROOT / rel).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def git_info() -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:  # pragma: no cover - git missing
            return ""

    status = run("status", "--porcelain", "--", *FINGERPRINT_FILES)
    return {
        "commit": run("rev-parse", "HEAD") or None,
        "branch": run("rev-parse", "--abbrev-ref", "HEAD") or None,
        "simulation_code_dirty": bool(status),
    }


# Code that produces raw episode records but is not in FINGERPRINT_FILES (hashed for provenance only;
# never part of episode keys, so recording it cannot invalidate cached results).
PROVENANCE_CODE_FILES = ("evaluation/runner.py", "rl/masked_router.py", "rl/sim_env.py")


def _sha256_pair(path: Path) -> dict[str, str]:
    data = path.read_bytes()
    return {"sha256": hashlib.sha256(data).hexdigest(),
            "sha256_lf": hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()}


def provenance_info(config_path: Path) -> dict[str, Any]:
    """Everything needed to attribute a run to the exact code, config and dependencies that ran.

    ``sha256`` is over the bytes on disk; ``sha256_lf`` over LF-normalised bytes (what git stores,
    comparable across checkouts with different line endings).
    """
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10).stdout
        except Exception:  # pragma: no cover - git missing
            return ""

    porcelain = [line for line in run("status", "--porcelain", "--untracked-files=all").splitlines() if line.strip()]
    tracked = sorted(line[3:] for line in porcelain if not line.startswith("??"))
    untracked = sorted(line[3:] for line in porcelain if line.startswith("??"))
    files = sorted(set(FINGERPRINT_FILES) | set(PROVENANCE_CODE_FILES))
    cfg = Path(config_path)
    cfg_abs = cfg if cfg.is_absolute() else REPO_ROOT / cfg
    lock = REPO_ROOT / "uv.lock"
    return {
        "git_head": run("rev-parse", "HEAD").strip() or None,
        "git_branch": run("rev-parse", "--abbrev-ref", "HEAD").strip() or None,
        "working_tree_dirty": bool(tracked or untracked),
        "tracked_changes": tracked,
        "untracked_files": untracked,
        "code_files": {rel: _sha256_pair(REPO_ROOT / rel) for rel in files if (REPO_ROOT / rel).exists()},
        "experiment_config_file": {"path": cfg.as_posix(), **_sha256_pair(cfg_abs)},
        "uv_lock": _sha256_pair(lock) if lock.exists() else None,
        "masked_router_code_hash": masked_router_code_hash(),
    }


def environment_info() -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    for pkg in REPORTED_PACKAGES:
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = None
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "packages": versions,
    }


# --------------------------------------------------------------------------- config
@dataclass
class ExperimentConfig:
    path: Path
    raw: dict[str, Any]

    @property
    def name(self) -> str:
        return str(self.raw["name"])

    @property
    def seeds(self) -> list[int]:
        s = self.raw["evaluation_seeds"]
        if isinstance(s, dict):
            return list(range(int(s.get("start", 0)), int(s.get("start", 0)) + int(s["count"])))
        return [int(x) for x in s]

    @property
    def scenarios(self) -> list[str]:
        return list(self.raw["scenarios"])

    @property
    def strategies(self) -> dict[str, dict[str, Any]]:
        return dict(self.raw["strategies"])

    @property
    def scenario_overrides(self) -> dict[str, Any]:
        return dict(self.raw.get("scenario_overrides") or {})


def load_experiment(path: str | Path, seeds: int | None = None) -> ExperimentConfig:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    for key in ("name", "scenarios", "strategies", "evaluation_seeds"):
        if key not in raw:
            raise ValueError(f"experiment config missing '{key}'")
    for sname, spec in raw["strategies"].items():
        if "router" not in spec or "scaler" not in spec:
            raise ValueError(f"strategy {sname} needs router and scaler")
    if seeds is not None:
        start = raw["evaluation_seeds"]["start"] if isinstance(raw["evaluation_seeds"], dict) else 0
        raw["evaluation_seeds"] = {"start": start, "count": int(seeds)}
    return ExperimentConfig(path=path, raw=raw)


PPO_ROUTERS = ("ppo", "ppo_masked")  # routers that load a routing checkpoint


def strategy_checkpoints(spec: dict[str, Any]) -> list[str]:
    """Names (keys of the experiment's ``checkpoints`` map) of the checkpoints a strategy uses.

    Defaults are ``routing`` / ``capacity``; a strategy may pick another entry with
    ``routing_checkpoint`` / ``capacity_checkpoint`` (e.g. to compare original and candidate
    policies in one experiment on identical traces).
    """
    out = []
    if spec["router"] in PPO_ROUTERS:
        out.append(str(spec.get("routing_checkpoint", "routing")))
    if spec["scaler"] == "ppo":
        out.append(str(spec.get("capacity_checkpoint", "capacity")))
    return out


SIM_ENV_FILE = "rl/sim_env.py"
MASKED_ROUTER_FILE = "rl/masked_router.py"


def masked_router_code_hash() -> str:
    code = (REPO_ROOT / MASKED_ROUTER_FILE).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(code).hexdigest()[:16]


def checkpoint_identity(meta: dict[str, Any]) -> str:
    """Hash that identifies a checkpoint *and* the code that builds its observations.

    v1 checkpoints use observation builders inside the fingerprinted files, so their identity is
    the file hash (unchanged from earlier runs). v2 checkpoints also depend on rl/sim_env.py.
    """
    if str((meta.get("training") or {}).get("obs_version", "v1")) == "v2":
        code = (REPO_ROOT / SIM_ENV_FILE).read_bytes().replace(b"\r\n", b"\n")
        return f"{meta['sha256']}+{hashlib.sha256(code).hexdigest()[:16]}"
    return str(meta["sha256"])


def episode_key(fingerprint: str, scen_hash: str, seed: int, sname: str, spec: dict, ckpt_hashes: dict[str, str]) -> str:
    ident = {
        "schema": RECORD_SCHEMA_VERSION,
        "sim": SIM_VERSION,
        "trace": TRACE_VERSION,
        "metrics": METRIC_VERSION,
        "code": fingerprint,
        "scenario": scen_hash,
        "seed": int(seed),
        "strategy": sname,
        "spec": spec,
        "checkpoints": {k: ckpt_hashes[k] for k in strategy_checkpoints(spec)},
    }
    if spec.get("router") == "ppo_masked":
        # only masked strategies depend on rl/masked_router.py; keys of all other strategies are unchanged
        ident["masked_router_code"] = masked_router_code_hash()
    return sha256_text(canonical_json(ident))


# --------------------------------------------------------------------------- worker
def _run_task(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate one trace and replay it for each requested strategy (runs in a worker process)."""
    cfg = payload["scenario_cfg"]
    seed = payload["seed"]
    policies: dict[str, NumpyMlpPolicy] = payload["policies"]
    t0 = time.time()
    trace = generate_trace(cfg, seed)
    thash = trace.trace_hash()
    gen_s = time.time() - t0
    out = []
    for sname, spec, key in payload["jobs"]:
        rec: dict[str, Any] = {"episode_key": key, "strategy": sname, "trace_hash": thash,
                               "n_requests": trace.n_requests, "seeds": trace.seeds.as_dict(),
                               "trace_generation_s": round(gen_s, 4)}
        t1 = time.time()
        try:
            rpol = policies.get(str(spec.get("routing_checkpoint", "routing")))
            cpol = policies.get(str(spec.get("capacity_checkpoint", "capacity")))
            router: Any
            if spec["router"] == "ppo_masked":
                if rpol is None:
                    raise ValueError("ppo_masked router requires a routing checkpoint")
                router = MaskedPPORouter(rpol, **(spec.get("router_kwargs") or {}))
            elif spec["router"] == "ppo" and rpol is not None and obs_version(rpol) == "v2":
                router = PPORouterV2(rpol)
            else:
                router = make_router(spec["router"], rpol, **(spec.get("router_kwargs") or {}))
            if spec["scaler"] == "ppo" and cpol is not None and obs_version(cpol) == "v2":
                scaler = PPOScalerV2(cpol, **(spec.get("scaler_kwargs") or {}))
            else:
                scaler = make_scaler(spec["scaler"], cpol, **(spec.get("scaler_kwargs") or {}))
            res = ClusterSimulator(trace, router, scaler).run()
            rec["status"] = "ok"
            rec["metrics"] = compute_episode_metrics(res, cfg)
            rec["timeseries_5s"] = downsample_timeseries(res, 5)
            rec["latency_histogram"] = latency_histogram(res, res.warmup_s, res.duration_s)
            rec["events"] = [e for e in res.events if e["kind"] not in ("worker_warming",)]
            rec["counters"] = res.counters
            rec["failure_schedule"] = [e.as_dict() for e in trace.failure_events]
            if payload.get("save_request_traces"):
                rec["requests"] = {
                    "arrival_s": [round(float(x), 4) for x in res.arrival_s],
                    "status": [int(x) for x in res.status],
                    "pool": [int(x) for x in res.pool],
                    "finish_s": [None if x != x else round(float(x), 4) for x in res.finish_s],
                    "cold": [bool(x) for x in res.cold],
                }
        except Exception as exc:  # keep going; record the failure explicitly
            rec["status"] = "error"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()
        rec["wall_time_s"] = round(time.time() - t1, 3)
        out.append(rec)
    return out


# --------------------------------------------------------------------------- orchestration
def experiment_dirs(name: str, results_root: Path = RESULTS_ROOT) -> dict[str, Path]:
    return {
        "raw": results_root / "raw" / name,
        "aggregated": results_root / "aggregated" / name,
        "reports": results_root / "reports" / name,
    }


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan_experiment(exp: ExperimentConfig) -> dict[str, Any]:
    """Resolve configs, checkpoints and the expected episode keys (no simulation)."""
    scen_cfgs = {}
    for name in exp.scenarios:
        scen_cfgs[name] = load_scenario(name, exp.scenario_overrides.get(name))
    needed = sorted({c for spec in exp.strategies.values() for c in strategy_checkpoints(spec)})
    ckpt_paths = exp.raw.get("checkpoints", {})
    ckpt_meta = {}
    for kind in needed:
        if kind not in ckpt_paths:
            raise ValueError(f"strategy requires a '{kind}' checkpoint but none is configured")
        p = REPO_ROOT / ckpt_paths[kind]
        if not p.exists():
            raise FileNotFoundError(f"checkpoint not found: {p}")
        meta = checkpoint_metadata(p)
        meta["path"] = Path(ckpt_paths[kind]).as_posix()  # repo-relative, portable
        ckpt_meta[kind] = meta
    ckpt_hashes = {k: checkpoint_identity(v) for k, v in ckpt_meta.items()}
    fp = code_fingerprint()
    keys = {}
    for scen in exp.scenarios:
        sh = scenario_hash(scen_cfgs[scen])
        for seed in exp.seeds:
            for sname, spec in exp.strategies.items():
                keys[(scen, seed, sname)] = episode_key(fp, sh, seed, sname, spec, ckpt_hashes)
    return {"scenario_cfgs": scen_cfgs, "checkpoints": ckpt_meta, "checkpoint_hashes": ckpt_hashes,
            "fingerprint": fp, "keys": keys}


def run_experiment(
    config_path: str | Path,
    workers: int | None = None,
    seeds: int | None = None,
    results_root: Path = RESULTS_ROOT,
    save_request_traces: bool | None = None,
    log=print,
) -> dict[str, Any]:
    exp = load_experiment(config_path, seeds=seeds)
    plan = plan_experiment(exp)
    dirs = experiment_dirs(exp.name, results_root)
    dirs["raw"].mkdir(parents=True, exist_ok=True)
    episodes_path = dirs["raw"] / "episodes.jsonl"
    run_id = f"{_dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    started = _dt.datetime.now(_dt.timezone.utc).isoformat()
    run_provenance = provenance_info(exp.path)  # before any episode runs

    # persist resolved configuration
    cfg_dir = dirs["raw"] / "config"
    (cfg_dir / "scenarios").mkdir(parents=True, exist_ok=True)
    (cfg_dir / "experiment.yaml").write_text(yaml.safe_dump(exp.raw, sort_keys=False), encoding="utf-8")
    for name, cfg in plan["scenario_cfgs"].items():
        (cfg_dir / "scenarios" / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    existing = {r["episode_key"]: r for r in read_records(episodes_path) if r.get("status") == "ok"}
    policies: dict[str, NumpyMlpPolicy] = {}
    for kind, meta in plan["checkpoints"].items():
        policies[kind] = NumpyMlpPolicy.from_sb3(REPO_ROOT / meta["path"])

    save_traces = bool(exp.raw.get("save_request_traces", False)) if save_request_traces is None else save_request_traces
    tasks = []
    reused = 0
    for scen in exp.scenarios:
        cfg = plan["scenario_cfgs"][scen]
        for seed in exp.seeds:
            jobs = []
            cached = []
            for sname, spec in exp.strategies.items():
                key = plan["keys"][(scen, seed, sname)]
                if key in existing:
                    cached.append(existing[key])
                else:
                    jobs.append((sname, spec, key))
            if cached:
                thash = generate_trace(cfg, seed).trace_hash()
                for rec in cached:
                    if rec.get("trace_hash") != thash:
                        sname = rec["strategy"]
                        jobs.append((sname, exp.strategies[sname], rec["episode_key"]))
                    else:
                        reused += 1
            if jobs:
                tasks.append({"scenario_cfg": cfg, "seed": seed, "jobs": jobs, "policies": policies,
                              "save_request_traces": save_traces})
    total_eps = sum(len(t["jobs"]) for t in tasks)
    log(f"[{exp.name}] {len(plan['keys'])} episodes planned, {reused} reused from cache, {total_eps} to run "
        f"in {len(tasks)} (scenario, seed) tasks")

    git = git_info()
    env = environment_info()
    common = {
        "schema_version": RECORD_SCHEMA_VERSION,
        "run_id": run_id,
        "experiment": exp.name,
        "git": git,
        "code_fingerprint": plan["fingerprint"],
        "sim_version": SIM_VERSION,
        "trace_version": TRACE_VERSION,
        "metric_version": METRIC_VERSION,
        "python": env["python"],
        "os": env["os"],
    }
    n_ok = n_err = 0
    t_start = time.time()
    if tasks:
        workers = workers or int(exp.raw.get("workers", 0)) or max(1, min(4, (os.cpu_count() or 2) - 1))
        workers = max(1, min(workers, len(tasks)))
        with open(episodes_path, "a", encoding="utf-8") as fout:
            def handle(results: list[dict[str, Any]], task: dict[str, Any]) -> None:
                nonlocal n_ok, n_err
                scen_name = task["scenario_cfg"]["name"]
                for rec in results:
                    spec = exp.strategies[rec["strategy"]]
                    full = dict(common)
                    full.update({
                        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                        "scenario": scen_name,
                        "scenario_family": task["scenario_cfg"].get("family"),
                        "scenario_hash": scenario_hash(task["scenario_cfg"]),
                        "router": spec["router"],
                        "scaler": spec["scaler"],
                        "strategy_spec": spec,
                        "checkpoints": {k: {"path": plan["checkpoints"][k]["path"],
                                            "sha256": plan["checkpoints"][k]["sha256"],
                                            "training_seed": plan["checkpoints"][k]["training"].get("training_seed")}
                                        for k in strategy_checkpoints(spec)},
                    })
                    full.update(rec)
                    fout.write(json.dumps(full, separators=(",", ":"), allow_nan=True) + "\n")
                    if rec["status"] == "ok":
                        n_ok += 1
                    else:
                        n_err += 1
                        log(f"  ERROR {scen_name} seed={task['seed']} {rec['strategy']}: {rec.get('error')}")
                fout.flush()

            done = 0
            if workers == 1:
                for task in tasks:
                    handle(_run_task(task), task)
                    done += 1
                    log(f"  [{done}/{len(tasks)}] {task['scenario_cfg']['name']} seed={task['seed']} "
                        f"({len(task['jobs'])} strategies) {time.time() - t_start:.0f}s")
            else:
                ctx = mp.get_context("spawn")
                with ctx.Pool(processes=workers) as pool:
                    for task, results in zip(tasks, pool.imap(_run_task, tasks), strict=True):
                        handle(results, task)
                        done += 1
                        log(f"  [{done}/{len(tasks)}] {task['scenario_cfg']['name']} seed={task['seed']} "
                            f"({len(task['jobs'])} strategies) {time.time() - t_start:.0f}s")

    manifest_path = dirs["raw"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"runs": []}
    expected = set(plan["keys"].values())
    all_records = read_records(episodes_path)
    ok_keys = {r["episode_key"] for r in all_records if r.get("status") == "ok"}
    complete = expected <= ok_keys
    manifest.update({
        "experiment": exp.name,
        "experiment_config": exp.raw,
        "experiment_config_path": exp.path.as_posix(),
        "code_fingerprint": plan["fingerprint"],
        "fingerprint_files": list(FINGERPRINT_FILES),
        "git": git,
        "environment": env,
        "versions": {"sim": SIM_VERSION, "trace": TRACE_VERSION, "metrics": METRIC_VERSION,
                     "record_schema": RECORD_SCHEMA_VERSION},
        "checkpoints": plan["checkpoints"],
        "scenarios": {n: {"hash": scenario_hash(c), "family": c.get("family")} for n, c in plan["scenario_cfgs"].items()},
        "evaluation_seeds": exp.seeds,
        "strategies": exp.strategies,
        "expected_episodes": len(expected),
        "completed_episodes": len(expected & ok_keys),
        "complete": complete,
        "episodes_file": episodes_path.name,
        "episodes_file_sha256": file_sha256(episodes_path) if episodes_path.exists() else None,
        "episodes_file_records": len(all_records),
    })
    manifest["runs"].append({
        "run_id": run_id, "started_utc": started, "finished_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "episodes_run_ok": n_ok, "episodes_run_error": n_err, "episodes_reused": reused,
        "wall_time_s": round(time.time() - t_start, 1),
        # code, config, lock and git state captured before the first episode ran (run_provenance);
        # checkpoints and environment come from the plan resolved at the start of this run
        "provenance": {**run_provenance, "environment": env,
                       "checkpoints": {k: v["sha256"] for k, v in plan["checkpoints"].items()},
                       "checkpoint_identities": plan["checkpoint_hashes"],
                       "scenarios": exp.scenarios,
                       "evaluation_seeds": {"first": exp.seeds[0], "last": exp.seeds[-1], "count": len(exp.seeds)}
                       if exp.seeds else None},
    })
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    log(f"[{exp.name}] ran {n_ok} ok / {n_err} errors, reused {reused}; complete={complete}; "
        f"raw records -> {episodes_path.relative_to(REPO_ROOT) if episodes_path.is_relative_to(REPO_ROOT) else episodes_path}")
    return {"experiment": exp.name, "ok": n_ok, "errors": n_err, "reused": reused, "complete": complete,
            "episodes_path": episodes_path, "manifest_path": manifest_path}
