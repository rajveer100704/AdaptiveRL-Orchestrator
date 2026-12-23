"""Scenario configuration, seed derivation and trace realization.

A *scenario* is a YAML file in ``configs/scenarios/`` deep-merged over ``_base.yaml``.
A *trace* is one realization of a scenario for one evaluation seed. The trace contains
everything stochastic that is external to the policies under test:

* the request arrival process (times, model ids, complexities),
* per-request uniform draws used for worker-error injection,
* the worker-failure schedule (explicit events and background random crashes),
* per-pool sequences of provisioning outcomes (delay, failure flag): the k-th spawn in a
  pool always gets the k-th pre-drawn outcome, whichever policy issued it (common random
  numbers), so competing policies face identical provisioning conditions.

Every policy evaluated for the same (scenario, evaluation seed) replays the same trace.
Each random stream has its own seed derived from the evaluation seed with
``numpy.random.SeedSequence`` so that, e.g., changing the failure schedule never changes
the arrival trace.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SCENARIO_DIR = Path(__file__).resolve().parent.parent / "configs" / "scenarios"
POOLS: tuple[str, ...] = ("cpu", "gpu", "quantized")
MODEL_ORDER: tuple[str, ...] = ("model_tiny", "model_medium", "model_large", "default")
TRACE_VERSION = "trace-v1"

# Stable stream identifiers for SeedSequence spawn keys. Never renumber.
STREAM_WORKLOAD = 1
STREAM_FAILURE = 2
STREAM_PROVISIONING = 3
STREAM_POLICY = 4
PROVISIONING_DRAWS_PER_POOL = 256


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_int(text: str) -> int:
    """Process-independent 32-bit integer for a string (``hash()`` is salted per process)."""
    return int(sha256_text(text)[:8], 16)


def load_scenario(name_or_path: str | Path, overrides: dict | None = None) -> dict:
    """Load a scenario by name (``configs/scenarios/<name>.yaml``) or path, merged over the base."""
    path = Path(name_or_path)
    if not path.suffix:
        path = SCENARIO_DIR / f"{name_or_path}.yaml"
    with open(SCENARIO_DIR / "_base.yaml", encoding="utf-8") as f:
        base = yaml.safe_load(f)
    with open(path, encoding="utf-8") as f:
        scen = yaml.safe_load(f) or {}
    cfg = deep_merge(base, scen)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    validate_scenario(cfg)
    return cfg


def validate_scenario(cfg: dict) -> None:
    for key in ("name", "duration_s", "warmup_s", "drain_s", "pools", "models", "lifecycle", "workload"):
        if key not in cfg:
            raise ValueError(f"scenario missing required key: {key}")
    if set(cfg["pools"]) != set(POOLS):
        raise ValueError(f"scenario pools must be exactly {POOLS}")
    if not 0 <= cfg["warmup_s"] < cfg["duration_s"]:
        raise ValueError("warmup_s must be in [0, duration_s)")
    pop = cfg["workload"]["popularity"]
    for shift in [pop] + [s["popularity"] for s in cfg["workload"].get("popularity_shifts", [])]:
        if set(shift) != set(MODEL_ORDER):
            raise ValueError(f"popularity must cover exactly {MODEL_ORDER}")
        if abs(sum(shift.values()) - 1.0) > 1e-6:
            raise ValueError("popularity probabilities must sum to 1")
    for ev in cfg.get("failures", {}).get("events", []):
        if ev["type"] not in ("crash", "correlated_crash", "stall"):
            raise ValueError(f"unknown failure event type {ev['type']}")
        if ev["pool"] not in POOLS:
            raise ValueError(f"unknown pool in failure event: {ev['pool']}")
    for comp in cfg["workload"].get("rate_profile", []):
        if comp["type"] not in ("sinusoid", "ramp", "burst", "drop", "repeated_burst"):
            raise ValueError(f"unknown rate profile component {comp['type']}")


def scenario_hash(cfg: dict) -> str:
    return sha256_text(canonical_json(cfg))


@dataclass(frozen=True)
class SeedBundle:
    """All seeds that determine one evaluation episode. Stored in every result record."""

    evaluation_seed: int
    workload_seed: int
    failure_seed: int
    provisioning_seed: int
    policy_seed: int

    def as_dict(self) -> dict:
        return {
            "evaluation_seed": self.evaluation_seed,
            "workload_seed": self.workload_seed,
            "failure_seed": self.failure_seed,
            "provisioning_seed": self.provisioning_seed,
            "policy_seed": self.policy_seed,
        }


def derive_seeds(evaluation_seed: int, scenario_name: str) -> SeedBundle:
    """Independent per-stream seeds from one evaluation seed.

    The policy seed deliberately does not depend on the scenario, so a stochastic policy
    (e.g. random routing) uses the same random stream structure in every scenario.
    """

    def child(stream: int, salt: int) -> int:
        ss = np.random.SeedSequence([int(evaluation_seed), salt, stream])
        return int(ss.generate_state(1, dtype=np.uint32)[0])

    scen = stable_int(scenario_name)
    return SeedBundle(
        evaluation_seed=int(evaluation_seed),
        workload_seed=child(STREAM_WORKLOAD, scen),
        failure_seed=child(STREAM_FAILURE, scen),
        provisioning_seed=child(STREAM_PROVISIONING, scen),
        policy_seed=child(STREAM_POLICY, 0),
    )


def rate_at(workload: dict, t: float) -> float:
    """Offered request rate (req/s) at time t: base_rate times the product of profile multipliers."""
    mult = 1.0
    for c in workload.get("rate_profile", []):
        typ = c["type"]
        if typ == "sinusoid":
            mult *= 1.0 + c["amplitude"] * np.sin(2 * np.pi * (t + c.get("phase_s", 0.0)) / c["period_s"])
        elif typ == "ramp":
            s, e, to = c["start_s"], c["end_s"], c["to_multiplier"]
            if t >= e:
                mult *= to
            elif t > s:
                mult *= 1.0 + (to - 1.0) * (t - s) / (e - s)
        elif typ in ("burst", "drop"):
            if c["start_s"] <= t < c["start_s"] + c["duration_s"]:
                mult *= c["multiplier"]
        elif typ == "repeated_burst":
            for k in range(int(c["count"])):
                st = c["start_s"] + k * c["period_s"]
                if st <= t < st + c["duration_s"]:
                    mult *= c["multiplier"]
                    break
    return max(0.0, float(workload["base_rate"]) * mult)


def popularity_at(workload: dict, t: float) -> np.ndarray:
    pop = workload["popularity"]
    for shift in sorted(workload.get("popularity_shifts", []), key=lambda s: s["at_s"]):
        if t >= shift["at_s"]:
            pop = shift["popularity"]
    return np.array([pop[m] for m in MODEL_ORDER], dtype=float)


def burst_windows(workload: dict) -> list[tuple[float, float]]:
    """(start, end) of every burst in the rate profile (used for queue-drain metrics)."""
    out: list[tuple[float, float]] = []
    for c in workload.get("rate_profile", []):
        if c["type"] == "burst":
            out.append((c["start_s"], c["start_s"] + c["duration_s"]))
        elif c["type"] == "repeated_burst":
            for k in range(int(c["count"])):
                st = c["start_s"] + k * c["period_s"]
                out.append((st, st + c["duration_s"]))
    return sorted(out)


@dataclass
class FailureEvent:
    time_s: float
    kind: str  # crash | correlated_crash | stall | random_crash
    pool: str
    count: int = 1
    fraction: float = 0.0
    duration_s: float = 0.0
    selector: float = 0.0  # uniform draw used to pick which worker is hit

    def as_dict(self) -> dict:
        return {
            "time_s": self.time_s,
            "kind": self.kind,
            "pool": self.pool,
            "count": self.count,
            "fraction": self.fraction,
            "duration_s": self.duration_s,
            "selector": round(self.selector, 6),
        }


@dataclass
class ScenarioTrace:
    scenario: dict
    seeds: SeedBundle
    arrival_s: np.ndarray  # float64, sorted
    model_idx: np.ndarray  # int8 index into MODEL_ORDER
    complexity: np.ndarray  # float64
    error_u: np.ndarray  # float64 uniform draws for request-error injection
    failure_events: list[FailureEvent]
    provisioning_delay_s: dict[str, np.ndarray]
    provisioning_fails: dict[str, np.ndarray]
    rate_series: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def n_requests(self) -> int:
        return int(self.arrival_s.shape[0])

    def trace_hash(self) -> str:
        h = hashlib.sha256()
        h.update(TRACE_VERSION.encode())
        for arr in (self.arrival_s, self.model_idx, self.complexity, self.error_u):
            h.update(np.ascontiguousarray(arr).tobytes())
        h.update(canonical_json([e.as_dict() for e in self.failure_events]).encode())
        for p in POOLS:
            h.update(np.ascontiguousarray(self.provisioning_delay_s[p]).tobytes())
            h.update(np.ascontiguousarray(self.provisioning_fails[p]).tobytes())
        return h.hexdigest()


def _draw_provisioning(lifecycle: dict, rng: np.random.Generator, n: int) -> np.ndarray:
    spec = lifecycle["provisioning_s"]
    if isinstance(spec, (int, float)):
        return np.full(n, float(spec))
    dist = spec.get("dist", "constant")
    if dist == "constant":
        return np.full(n, float(spec["value"]))
    if dist == "lognormal":
        d = float(spec["median"]) * np.exp(float(spec["sigma"]) * rng.standard_normal(n))
        return np.minimum(d, float(spec.get("max", np.inf)))
    if dist == "uniform":
        return rng.uniform(float(spec["low"]), float(spec["high"]), n)
    raise ValueError(f"unknown provisioning distribution {dist}")


def generate_trace(cfg: dict, evaluation_seed: int) -> ScenarioTrace:
    """Realize a scenario for one evaluation seed. Pure function of (cfg, evaluation_seed)."""
    seeds = derive_seeds(evaluation_seed, cfg["name"])
    wl = cfg["workload"]
    horizon = int(cfg["duration_s"])

    # --- workload stream -------------------------------------------------------------
    rng_w = np.random.default_rng(seeds.workload_seed)
    rates = np.array([rate_at(wl, t + 0.5) for t in range(horizon)])
    counts = rng_w.poisson(rates)
    arrivals: list[np.ndarray] = []
    models: list[np.ndarray] = []
    for t in range(horizon):
        n = int(counts[t])
        if n == 0:
            continue
        arrivals.append(t + np.sort(rng_w.random(n)))
        models.append(rng_w.choice(len(MODEL_ORDER), size=n, p=popularity_at(wl, t)))
    arrival_s = np.concatenate(arrivals) if arrivals else np.zeros(0)
    model_idx = (np.concatenate(models) if models else np.zeros(0)).astype(np.int8)
    lo, hi = wl.get("complexity", [0.1, 0.9])
    complexity = rng_w.uniform(lo, hi, arrival_s.shape[0])
    error_u = rng_w.random(arrival_s.shape[0])

    # --- failure stream --------------------------------------------------------------
    rng_f = np.random.default_rng(seeds.failure_seed)
    fcfg = cfg.get("failures", {})
    events: list[FailureEvent] = []
    for ev in fcfg.get("events", []):
        events.append(
            FailureEvent(
                time_s=float(ev["at_s"]),
                kind=ev["type"],
                pool=ev["pool"],
                count=int(ev.get("count", 1)),
                fraction=float(ev.get("fraction", 0.0)),
                duration_s=float(ev.get("duration_s", 0.0)),
                selector=float(rng_f.random()),
            )
        )
    rate_wh = float(fcfg.get("random_crash_rate_per_worker_hour", 0.0))
    if rate_wh > 0:
        # Background crash opportunities per pool as a Poisson process sized for the pool's
        # initial worker count; at each opportunity one ACTIVE worker (if any) is crashed.
        for pool in POOLS:
            lam = rate_wh / 3600.0 * max(1, int(cfg["pools"][pool]["initial_workers"]))
            tc = 0.0
            while True:
                tc += float(rng_f.exponential(1.0 / lam))
                if tc >= horizon:
                    break
                events.append(FailureEvent(time_s=float(np.floor(tc)), kind="random_crash", pool=pool,
                                           selector=float(rng_f.random())))
    events.sort(key=lambda e: (e.time_s, POOLS.index(e.pool), e.kind))

    # --- provisioning stream (common random numbers per pool) ------------------------
    rng_p = np.random.default_rng(seeds.provisioning_seed)
    lc = cfg["lifecycle"]
    prov_delay: dict[str, np.ndarray] = {}
    prov_fail: dict[str, np.ndarray] = {}
    for pool in POOLS:
        prov_delay[pool] = _draw_provisioning(lc, rng_p, PROVISIONING_DRAWS_PER_POOL)
        prov_fail[pool] = rng_p.random(PROVISIONING_DRAWS_PER_POOL) < float(lc.get("provisioning_failure_probability", 0.0))

    return ScenarioTrace(
        scenario=cfg,
        seeds=seeds,
        arrival_s=arrival_s,
        model_idx=model_idx,
        complexity=complexity,
        error_u=error_u,
        failure_events=events,
        provisioning_delay_s=prov_delay,
        provisioning_fails=prov_fail,
        rate_series=rates,
    )
