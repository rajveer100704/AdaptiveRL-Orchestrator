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
* Fallback-ranking follow-up (``docs/fallback_ranking_followup_registration.yaml``): routers
  ``ppo_r0`` / ``ppo_rank`` / ``ppo_ll`` / ``ppo_fixed`` (``rl/fallback_routers.py``), the
  ``replay`` scaler (``replay_source: <strategy>``) and ``instrument: true`` produce instrumented
  episodes with a compressed per-episode sidecar (``rl/episode_instrumentation.py``). A strategy
  may be restricted to some scenarios (``scenarios: [...]``). Strategies without these keys keep
  their records and episode keys unchanged.
* The manifest names each run when it starts (``status: "started"``), so an interrupted run
  still leaves its provenance; the same run entry is completed at the end.
* ``only_strategies`` runs a subset of the strategies (one segment of a segmented run, registration
  ``execution.segmentation``); the run entry records the subset and its completeness covers only
  those strategies. Replay strategies whose source is outside the subset resolve it from the cached
  record's sidecar.
* Registered guards (``execution.safeguards``, ``go_no_go.G3_holdout_segment``), checked only between
  tasks so every written record is complete: free disk on the results root's drive below
  ``MIN_FREE_DISK_GB`` stops the run (``stopped_disk_guard``); an episode of a fallback router
  (``ppo_r0`` ... ``ppo_fixed``) outside ``worker_failures`` with an ineligible original pick or fewer
  than three eligible pools at a decision is written and then stops the run
  (``stopped_structural_violation``, offending keys in the run entry).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import multiprocessing as mp
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from evaluation.metrics import METRIC_VERSION, compute_episode_metrics, downsample_timeseries, latency_histogram
from rl.cluster_sim import SIM_VERSION, ClusterSimulator
from rl.episode_instrumentation import (
    RecordingScaler,
    ReplayScaler,
    action_sequence_sha256,
    build_episode_instrumentation,
    load_sidecar,
    write_sidecar,
)
from rl.fallback_routers import FALLBACK_ROUTERS, ROUTER_RULES, FallbackPPORouter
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
PROVENANCE_CODE_FILES = ("evaluation/runner.py", "rl/masked_router.py", "rl/sim_env.py",
                         "rl/fallback_routers.py", "rl/episode_instrumentation.py")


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
        "fallback_code_hash": fallback_code_hash(),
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
    validate_followup_strategies(raw)
    return ExperimentConfig(path=path, raw=raw)


PPO_ROUTERS = ("ppo", "ppo_masked") + FALLBACK_ROUTERS  # routers that load a routing checkpoint
REPLAY_SCALER = "replay"


def is_replay(spec: dict[str, Any]) -> bool:
    return spec.get("scaler") == REPLAY_SCALER


def is_instrumented(spec: dict[str, Any]) -> bool:
    """Strategies of the fallback follow-up: they get a sidecar and an ``instrumentation`` block."""
    return spec.get("router") in FALLBACK_ROUTERS or is_replay(spec) or spec.get("instrument") is True


def strategy_scenarios(exp: ExperimentConfig, sname: str) -> list[str]:
    """Scenarios a strategy runs in: the optional per-strategy ``scenarios`` filter, else all."""
    only = exp.strategies[sname].get("scenarios")
    return [s for s in exp.scenarios if only is None or s in only]


def planned_episodes(exp: ExperimentConfig) -> list[tuple[str, int, str]]:
    """(scenario, seed, strategy) of every planned episode, honouring per-strategy scenario filters."""
    return [(scen, seed, sname) for scen in exp.scenarios for seed in exp.seeds
            for sname in exp.strategies if scen in strategy_scenarios(exp, sname)]


def full_dump_for(spec: dict[str, Any], scenario: str, seed: int) -> bool:
    if not is_instrumented(spec) or int(seed) not in [int(s) for s in spec.get("full_dump_seeds") or []]:
        return False
    only = spec.get("full_dump_scenarios")
    return only is None or scenario in only


def validate_followup_strategies(raw: dict[str, Any]) -> None:
    """Checks for the follow-up keys (scenario filters, full dumps, replay sources)."""
    scenarios = list(raw["scenarios"])
    strategies = raw["strategies"]
    for sname, spec in strategies.items():
        for key in ("scenarios", "full_dump_scenarios"):
            if key in spec:
                only = spec[key]
                if not isinstance(only, list) or not only or any(s not in scenarios for s in only):
                    raise ValueError(f"strategy {sname}: '{key}' must be a non-empty list of experiment scenarios")
        if "full_dump_seeds" in spec and not is_instrumented(spec):
            raise ValueError(f"strategy {sname}: full_dump_seeds needs an instrumented strategy")
        if spec["router"] in FALLBACK_ROUTERS and spec.get("router_kwargs"):
            raise ValueError(f"strategy {sname}: fallback routers take no router_kwargs")
        if "replay_source" in spec and not is_replay(spec):
            raise ValueError(f"strategy {sname}: replay_source needs scaler: replay")
        if not is_replay(spec):
            continue
        src_name = spec.get("replay_source")
        if src_name not in strategies:
            raise ValueError(f"strategy {sname}: replay_source {src_name!r} is not a strategy of this experiment")
        src = strategies[src_name]
        if spec["router"] not in FALLBACK_ROUTERS:
            raise ValueError(f"strategy {sname}: action replay needs one of the routers {FALLBACK_ROUTERS}")
        if src.get("router") != "ppo_r0" or src.get("scaler") != "threshold":
            raise ValueError(f"strategy {sname}: replay source {src_name} must be router ppo_r0 with scaler threshold")
        if str(src.get("routing_checkpoint", "routing")) != str(spec.get("routing_checkpoint", "routing")):
            raise ValueError(f"strategy {sname}: replay source {src_name} must use the same routing checkpoint")
        if spec.get("scaler_kwargs"):
            raise ValueError(f"strategy {sname}: the replay scaler takes no scaler_kwargs")
        mine = spec.get("scenarios") or scenarios
        theirs = src.get("scenarios") or scenarios
        if any(s not in theirs for s in mine):
            raise ValueError(f"strategy {sname}: replay source {src_name} does not run in every scenario of {sname}")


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


FALLBACK_CODE_FILES = ("rl/fallback_routers.py", "rl/episode_instrumentation.py")


def fallback_code_hash() -> str:
    """Hash of the follow-up router and instrumentation code (part of instrumented episode keys only)."""
    h = hashlib.sha256()
    for rel in FALLBACK_CODE_FILES:
        h.update(rel.encode())
        h.update((REPO_ROOT / rel).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def checkpoint_identity(meta: dict[str, Any]) -> str:
    """Hash that identifies a checkpoint *and* the code that builds its observations.

    v1 checkpoints use observation builders inside the fingerprinted files, so their identity is
    the file hash (unchanged from earlier runs). v2 checkpoints also depend on rl/sim_env.py.
    """
    if str((meta.get("training") or {}).get("obs_version", "v1")) == "v2":
        code = (REPO_ROOT / SIM_ENV_FILE).read_bytes().replace(b"\r\n", b"\n")
        return f"{meta['sha256']}+{hashlib.sha256(code).hexdigest()[:16]}"
    return str(meta["sha256"])


def episode_key(fingerprint: str, scen_hash: str, seed: int, sname: str, spec: dict, ckpt_hashes: dict[str, str],
                replay_source_key: str | None = None) -> str:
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
    if is_instrumented(spec):
        # only follow-up strategies depend on the fallback router / instrumentation code
        ident["fallback_code"] = fallback_code_hash()
    if is_replay(spec):
        if not replay_source_key:
            raise ValueError(f"replay strategy {sname} needs its source episode key")
        ident["replay_source_key"] = replay_source_key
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
    # action replay: a replay strategy runs after its source; sources found in this task hand their
    # recorded actions over in-process, cached sources arrive pre-verified in payload["replay_sources"]
    jobs = sorted(payload["jobs"], key=lambda j: is_replay(j[1]))  # stable: config order otherwise
    needed_sources = {str(spec["replay_source"]) for _, spec, _ in jobs if is_replay(spec)}
    produced: dict[str, dict[str, Any]] = {}
    duration = int(cfg["duration_s"])
    interval = int((cfg.get("control") or {}).get("decision_interval_s", 1))
    for sname, spec, key in jobs:
        rec: dict[str, Any] = {"episode_key": key, "strategy": sname, "trace_hash": thash,
                               "n_requests": trace.n_requests, "seeds": trace.seeds.as_dict(),
                               "trace_generation_s": round(gen_s, 4)}
        t1 = time.time()
        instrumented = is_instrumented(spec)
        try:
            rpol = policies.get(str(spec.get("routing_checkpoint", "routing")))
            cpol = policies.get(str(spec.get("capacity_checkpoint", "capacity")))
            router: Any
            if spec["router"] == "ppo_masked":
                if rpol is None:
                    raise ValueError("ppo_masked router requires a routing checkpoint")
                router = MaskedPPORouter(rpol, **(spec.get("router_kwargs") or {}))
            elif spec["router"] in FALLBACK_ROUTERS:
                if rpol is None:
                    raise ValueError(f"{spec['router']} router requires a routing checkpoint")
                router = FallbackPPORouter(rpol, ROUTER_RULES[spec["router"]],
                                           full_dump=full_dump_for(spec, cfg["name"], seed))
            elif spec["router"] == "ppo" and rpol is not None and obs_version(rpol) == "v2":
                router = PPORouterV2(rpol)
            else:
                router = make_router(spec["router"], rpol, **(spec.get("router_kwargs") or {}))
            replay_src: dict[str, Any] | None = None
            scaler: Any
            if is_replay(spec):
                replay_src = _replay_source(sname, spec, produced, payload)
                scaler = ReplayScaler(replay_src["action_ticks"], replay_src["actions"])
            elif spec["scaler"] == "ppo" and cpol is not None and obs_version(cpol) == "v2":
                scaler = PPOScalerV2(cpol, **(spec.get("scaler_kwargs") or {}))
            else:
                scaler = make_scaler(spec["scaler"], cpol, **(spec.get("scaler_kwargs") or {}))
            if instrumented:
                scaler = RecordingScaler(scaler)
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
            if instrumented:
                info, arrays = build_episode_instrumentation(res, router, scaler, interval, duration, replay_src)
                if payload.get("sidecar_dir") is None:
                    raise ValueError("instrumented strategies need a sidecar directory")
                rec["sidecar"] = write_sidecar(Path(payload["sidecar_dir"]), key, arrays, REPO_ROOT)
                rec["instrumentation"] = info
                if replay_src is not None:
                    rec["replay_source_key"] = replay_src["source_key"]
                    rec["replay_source_action_sha256"] = replay_src["action_sha256"]
                if sname in needed_sources:
                    produced[sname] = {"source_key": key, "action_sha256": info["action_sequence_sha256"],
                                       **{k: arrays[k] for k in _REPLAY_SOURCE_ARRAYS}}
        except Exception as exc:  # keep going; record the failure explicitly
            rec["status"] = "error"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc()
            if instrumented:
                for k in ("metrics", "sidecar", "instrumentation", "replay_source_key", "replay_source_action_sha256"):
                    rec.pop(k, None)
            if sname in needed_sources:
                produced[sname] = {"error": f"replay source {sname} failed in this task: {rec['error']}"}
        rec["wall_time_s"] = round(time.time() - t1, 3)
        out.append(rec)
    return out


_REPLAY_SOURCE_ARRAYS = ("action_ticks", "actions", "final_pool", "snapshots", "snapshot_identity", "realized")


def _replay_source(sname: str, spec: dict[str, Any], produced: dict[str, dict[str, Any]],
                   payload: dict[str, Any]) -> dict[str, Any]:
    """Recorded actions (and comparison arrays) of a replay strategy's source episode, or raise."""
    src_name = str(spec["replay_source"])
    expected_key = (payload.get("replay_source_keys") or {}).get(sname)
    src = produced.get(src_name)
    if src is None:
        src = (payload.get("replay_sources") or {}).get(sname)
    if src is None:
        raise ValueError(f"replay source {src_name} is missing: it neither ran in this task nor has a cached record")
    if "error" in src:
        raise ValueError(str(src["error"]))
    if expected_key is not None and src["source_key"] != expected_key:
        raise ValueError(f"replay source {src_name} has episode key {src['source_key']}, expected {expected_key}")
    if action_sequence_sha256(src["action_ticks"], src["actions"]) != src["action_sha256"]:
        raise ValueError(f"replay source {src_name}: recorded actions do not match their action-sequence sha256")
    return src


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
    scen_hashes = {scen: scenario_hash(scen_cfgs[scen]) for scen in exp.scenarios}
    planned = planned_episodes(exp)
    # sources first (a replay key contains its source's key), then insert in the usual order
    direct = {(scen, seed, sname): episode_key(fp, scen_hashes[scen], seed, sname, exp.strategies[sname], ckpt_hashes)
              for scen, seed, sname in planned if not is_replay(exp.strategies[sname])}
    for scen, seed, sname in planned:
        spec = exp.strategies[sname]
        if is_replay(spec):
            src_key = direct[(scen, seed, str(spec["replay_source"]))]
            keys[(scen, seed, sname)] = episode_key(fp, scen_hashes[scen], seed, sname, spec, ckpt_hashes,
                                                    replay_source_key=src_key)
        else:
            keys[(scen, seed, sname)] = direct[(scen, seed, sname)]
    return {"scenario_cfgs": scen_cfgs, "checkpoints": ckpt_meta, "checkpoint_hashes": ckpt_hashes,
            "fingerprint": fp, "keys": keys}


def _load_cached_replay_source(rec: dict[str, Any] | None, src_name: str, src_key: str) -> dict[str, Any]:
    """Recorded actions of a cached source episode, after verifying the sidecar and action hashes."""
    if rec is None:
        return {"error": f"replay source {src_name} has no successful record (episode key {src_key})"}
    try:
        ref = rec.get("sidecar")
        info = rec.get("instrumentation") or {}
        if not ref or "action_sequence_sha256" not in info:
            raise ValueError("record has no sidecar or no action-sequence sha256")
        arrays = load_sidecar(ref, REPO_ROOT)  # verifies the sidecar sha256
        digest = action_sequence_sha256(arrays["action_ticks"], arrays["actions"])
        if digest != info["action_sequence_sha256"]:
            raise ValueError(f"action-sequence sha256 {digest} != recorded {info['action_sequence_sha256']}")
        return {"source_key": src_key, "action_sha256": digest, **{k: arrays[k] for k in _REPLAY_SOURCE_ARRAYS}}
    except Exception as exc:
        return {"error": f"cached replay source {src_name} ({src_key}) is unusable: {type(exc).__name__}: {exc}"}


def _write_manifest(path: Path, top: dict[str, Any], run_entry: dict[str, Any]) -> None:
    """Update the experiment-level fields and insert or replace this run's entry (atomic write)."""
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"runs": []}
    manifest.update(top)
    runs = manifest.setdefault("runs", [])
    for i, r in enumerate(runs):
        if r.get("run_id") == run_entry["run_id"]:
            runs[i] = run_entry
            break
    else:
        runs.append(run_entry)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- run guards
MIN_FREE_DISK_GB = 1.5  # registration execution.safeguards.stop_own_process_if.free_disk_gb_below
STRUCTURAL_EXEMPT_SCENARIOS = ("worker_failures",)
STRUCTURAL_MIN_ELIGIBLE_POOLS = 3
STATUS_DISK_GUARD = "stopped_disk_guard"
STATUS_STRUCTURAL = "stopped_structural_violation"


def free_disk_gb(path: Path) -> float:
    """Free space (GB) on the drive holding ``path`` (monkeypatched in tests)."""
    return shutil.disk_usage(path).free / 1024**3


def structural_violation(rec: dict[str, Any], spec: dict[str, Any], scenario: str) -> dict[str, Any] | None:
    """G3 structural rule: a fallback-router episode outside worker_failures must never see an
    ineligible original pick nor fewer than three eligible pools at a decision. Returns the
    offending summary, or None (also for error records and strategies the rule does not cover)."""
    if spec.get("router") not in FALLBACK_ROUTERS or scenario in STRUCTURAL_EXEMPT_SCENARIOS:
        return None
    if rec.get("status") != "ok":
        return None
    info = rec.get("instrumentation") or {}
    n_inelig = info.get("n_orig_ineligible")
    min_elig = info.get("min_eligible_pool_count")
    bad = (n_inelig is not None and int(n_inelig) > 0) or (
        min_elig is not None and int(min_elig) < STRUCTURAL_MIN_ELIGIBLE_POOLS)
    if not bad:
        return None
    return {"episode_key": rec["episode_key"], "scenario": scenario, "strategy": rec.get("strategy"),
            "evaluation_seed": (rec.get("seeds") or {}).get("evaluation_seed"),
            "n_orig_ineligible": n_inelig, "min_eligible_pool_count": min_elig}


def run_experiment(
    config_path: str | Path,
    workers: int | None = None,
    seeds: int | None = None,
    results_root: Path = RESULTS_ROOT,
    save_request_traces: bool | None = None,
    log=print,
    only_strategies: list[str] | None = None,
    stop_check: Callable[[], str | None] | None = None,
    structural_stop: bool = True,
) -> dict[str, Any]:
    """Run (or resume) an experiment.

    ``only_strategies``: run only these strategies (the others are neither run nor counted as
    missing for this run's status). ``stop_check``: optional callable checked between tasks; a
    non-empty return value stops the run with that string as its status. ``structural_stop``: the
    G3 structural rule (see ``structural_violation``), on by default.
    """
    exp = load_experiment(config_path, seeds=seeds)
    if only_strategies is not None:
        unknown = [s for s in only_strategies if s not in exp.strategies]
        if unknown or not only_strategies:
            raise ValueError(f"only_strategies: unknown or empty strategy selection {unknown}")
    selected = set(exp.strategies) if only_strategies is None else set(only_strategies)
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
    sidecar_dir = dirs["raw"] / "sidecars"
    tasks = []
    reused = 0
    for scen in exp.scenarios:
        cfg = plan["scenario_cfgs"][scen]
        for seed in exp.seeds:
            jobs = []
            cached = []
            for sname, spec in exp.strategies.items():
                if (scen, seed, sname) not in plan["keys"] or sname not in selected:
                    continue  # strategy restricted to other scenarios, or not in this run's subset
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
                task: dict[str, Any] = {"scenario_cfg": cfg, "seed": seed, "jobs": jobs, "policies": policies,
                                        "save_request_traces": save_traces}
                if any(is_instrumented(spec) for _, spec, _ in jobs):
                    job_names = {j[0] for j in jobs}
                    replay_keys: dict[str, str] = {}
                    replay_sources: dict[str, dict[str, Any]] = {}
                    for sname, spec, _ in jobs:
                        if not is_replay(spec):
                            continue
                        src = str(spec["replay_source"])
                        src_key = plan["keys"][(scen, seed, src)]
                        replay_keys[sname] = src_key
                        if src not in job_names:  # cached source: load and verify its recorded actions
                            replay_sources[sname] = _load_cached_replay_source(existing.get(src_key), src, src_key)
                    task.update({"sidecar_dir": str(sidecar_dir), "replay_source_keys": replay_keys,
                                 "replay_sources": replay_sources})
                tasks.append(task)
    total_eps = sum(len(t["jobs"]) for t in tasks)
    run_keys = {k for (_scen, _seed, sname), k in plan["keys"].items() if sname in selected}
    subset_note = "" if only_strategies is None else f" (subset of {len(only_strategies)} strategies: {len(run_keys)})"
    log(f"[{exp.name}] {len(plan['keys'])} episodes planned{subset_note}, {reused} reused from cache, "
        f"{total_eps} to run in {len(tasks)} (scenario, seed) tasks")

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
    manifest_path = dirs["raw"] / "manifest.json"
    expected = set(plan["keys"].values())

    def manifest_top() -> dict[str, Any]:
        all_records = read_records(episodes_path)
        ok_keys = {r["episode_key"] for r in all_records if r.get("status") == "ok"}
        return {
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
            "scenarios": {n: {"hash": scenario_hash(c), "family": c.get("family")}
                          for n, c in plan["scenario_cfgs"].items()},
            "evaluation_seeds": exp.seeds,
            "strategies": exp.strategies,
            "expected_episodes": len(expected),
            "completed_episodes": len(expected & ok_keys),
            "complete": expected <= ok_keys,
            "episodes_file": episodes_path.name,
            "episodes_file_sha256": file_sha256(episodes_path) if episodes_path.exists() else None,
            "episodes_file_records": len(all_records),
        }

    # code, config, lock and git state captured before the first episode ran (run_provenance);
    # checkpoints and environment come from the plan resolved at the start of this run
    provenance = {**run_provenance, "environment": env,
                  "checkpoints": {k: v["sha256"] for k, v in plan["checkpoints"].items()},
                  "checkpoint_identities": plan["checkpoint_hashes"],
                  "scenarios": exp.scenarios,
                  "evaluation_seeds": {"first": exp.seeds[0], "last": exp.seeds[-1], "count": len(exp.seeds)}
                  if exp.seeds else None}
    run_entry: dict[str, Any] = {"run_id": run_id, "status": "started", "started_utc": started,
                                 "episodes_planned_to_run": total_eps, "episodes_reused": reused,
                                 "provenance": provenance}
    if only_strategies is not None:
        run_entry["only_strategies"] = list(only_strategies)
        run_entry["episodes_expected_in_run"] = len(run_keys)
    _write_manifest(manifest_path, manifest_top(), run_entry)  # an interrupted run still names itself

    n_ok = n_err = 0
    t_start = time.time()
    stop_status: str | None = None
    stop_detail: dict[str, Any] = {}
    violations: list[dict[str, Any]] = []

    def guard_status() -> str | None:
        """Checked between tasks only (never mid-record)."""
        disk = free_disk_gb(results_root)
        if disk < MIN_FREE_DISK_GB:
            stop_detail["free_disk_gb"] = round(disk, 3)
            return STATUS_DISK_GUARD
        if stop_check is not None:
            return stop_check() or None
        return None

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
                    if structural_stop:
                        bad = structural_violation(rec, spec, scen_name)
                        if bad is not None:
                            violations.append(bad)
                            log(f"  STRUCTURAL VIOLATION {scen_name} seed={task['seed']} {rec['strategy']}: "
                                f"n_orig_ineligible={bad['n_orig_ineligible']} "
                                f"min_eligible_pool_count={bad['min_eligible_pool_count']}")
                fout.flush()  # the whole task's records are complete on disk before any stop

            def boundary_stop() -> str | None:
                """Record boundary (between tasks): structural rule first, then the guards."""
                if violations:
                    return STATUS_STRUCTURAL
                return guard_status()

            done = 0
            stop_status = boundary_stop()
            if stop_status is None and workers == 1:
                for task in tasks:
                    handle(_run_task(task), task)
                    done += 1
                    log(f"  [{done}/{len(tasks)}] {task['scenario_cfg']['name']} seed={task['seed']} "
                        f"({len(task['jobs'])} strategies) {time.time() - t_start:.0f}s")
                    if done < len(tasks) or violations:
                        stop_status = boundary_stop()
                        if stop_status is not None:
                            break
            elif stop_status is None:
                ctx = mp.get_context("spawn")
                with ctx.Pool(processes=workers) as pool:  # leaving the block terminates pending tasks
                    for task, results in zip(tasks, pool.imap(_run_task, tasks), strict=True):
                        handle(results, task)
                        done += 1
                        log(f"  [{done}/{len(tasks)}] {task['scenario_cfg']['name']} seed={task['seed']} "
                            f"({len(task['jobs'])} strategies) {time.time() - t_start:.0f}s")
                        if done < len(tasks) or violations:
                            stop_status = boundary_stop()
                            if stop_status is not None:
                                break

    top = manifest_top()
    ok_keys = {r["episode_key"] for r in read_records(episodes_path) if r.get("status") == "ok"}
    complete = run_keys <= ok_keys  # this run's strategies only (all of them without a subset)
    status = stop_status or ("complete" if complete else "incomplete")
    run_entry = {
        "run_id": run_id, "status": status,
        "started_utc": started, "finished_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "episodes_run_ok": n_ok, "episodes_run_error": n_err, "episodes_reused": reused,
        "wall_time_s": round(time.time() - t_start, 1),
        "provenance": provenance,
    }
    if only_strategies is not None:
        run_entry["only_strategies"] = list(only_strategies)
        run_entry["episodes_expected_in_run"] = len(run_keys)
        run_entry["episodes_completed_in_run"] = len(run_keys & ok_keys)
    if stop_status is not None:
        run_entry["stop"] = {"status": stop_status, **stop_detail}
    if violations:
        run_entry["structural_violations"] = violations
        run_entry["structural_violation_keys"] = [v["episode_key"] for v in violations]
    _write_manifest(manifest_path, top, run_entry)
    log(f"[{exp.name}] ran {n_ok} ok / {n_err} errors, reused {reused}; status={status}; complete={complete}; "
        f"raw records -> {episodes_path.relative_to(REPO_ROOT) if episodes_path.is_relative_to(REPO_ROOT) else episodes_path}")
    return {"experiment": exp.name, "run_id": run_id, "status": status, "stopped": stop_status is not None,
            "ok": n_ok, "errors": n_err, "reused": reused, "complete": complete,
            "experiment_complete": bool(top["complete"]), "structural_violations": violations,
            "episodes_path": episodes_path, "manifest_path": manifest_path}
