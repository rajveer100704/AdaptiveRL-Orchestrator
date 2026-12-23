"""Canonical episode metrics (``metrics-v1``).

Every metric reported by the experiment runner, the regression pipeline, the aggregation and
the plots is computed here, from one simulated episode (:class:`rl.cluster_sim.SimResult`).

Measurement window ``W = [warmup_s, duration_s)`` with length ``|W|``.

* **Cohort metrics** (latency, success/failure/timeout rates) use the requests that *arrived*
  in ``W``; their outcome is followed to completion (the simulator runs ``drain_s`` extra
  seconds with no arrivals so that every request in the cohort resolves).
* **Rate metrics** (throughput, cost) use events that *happened* in ``W``: e.g. successful
  throughput = successful completions with finish time in ``W`` divided by ``|W|``. Offered
  load is never used as a substitute for measured throughput.
* Utilization, capacity and memory values are **modeled** quantities of the simulator
  (slot occupancy and model-cache occupancy), not hardware measurements.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from rl.cluster_sim import (
    ST_FAILED_CRASH,
    ST_FAILED_ERROR,
    ST_REJECTED,
    ST_SUCCESS,
    ST_TIMEOUT_LATE,
    ST_TIMEOUT_QUEUE,
    ST_UNFINISHED,
    SimResult,
)
from rl.scenarios import POOLS, burst_windows

METRIC_VERSION = "metrics-v1"
NAN = float("nan")

# name -> (unit, direction, description). direction: "lower" | "higher" | "none"
METRIC_DEFINITIONS: dict[str, tuple[str, str, str]] = {
    "latency_mean_s": ("s", "lower", "Mean end-to-end latency (arrival to completion) of successful requests in the cohort."),
    "latency_p50_s": ("s", "lower", "Median (p50) end-to-end latency of successful requests."),
    "latency_p95_s": ("s", "lower", "95th percentile end-to-end latency of successful requests (all samples in W, not the last batch)."),
    "latency_p99_s": ("s", "lower", "99th percentile end-to-end latency of successful requests."),
    "latency_max_s": ("s", "lower", "Maximum end-to-end latency of successful requests."),
    "n_offered": ("requests", "none", "Requests that arrived in W."),
    "n_success": ("requests", "higher", "Cohort requests that completed successfully within the timeout."),
    "n_failed": ("requests", "lower", "Cohort requests that failed (worker error or worker crash)."),
    "n_timeout": ("requests", "lower", "Cohort requests that timed out (in queue or finished after the deadline)."),
    "n_rejected": ("requests", "lower", "Cohort requests rejected at admission because the target queue was full."),
    "offered_rps": ("req/s", "none", "Arrivals in W / |W| (offered load)."),
    "admitted_rps": ("req/s", "none", "Arrivals in W that were admitted to a queue / |W|."),
    "completed_rps": ("req/s", "higher", "Requests whose processing ended in W (success, error or late) / |W|."),
    "successful_rps": ("req/s", "higher", "Successful completions with finish time in W / |W| (measured throughput)."),
    "failed_rps": ("req/s", "lower", "Requests that failed (error or crash) in W / |W|."),
    "dropped_rps": ("req/s", "lower", "Requests rejected or expired in queue in W / |W|."),
    "success_rate": ("fraction", "higher", "n_success / n_offered."),
    "request_failure_rate": ("fraction", "lower", "n_failed / n_offered."),
    "timeout_rate": ("fraction", "lower", "n_timeout / n_offered."),
    "rejection_rate": ("fraction", "lower", "n_rejected / n_offered."),
    "cost_total": ("CU", "lower", "Modeled infrastructure cost billed in W (all components)."),
    "cost_per_request": ("CU/request", "lower", "cost_total / n_offered."),
    "cost_per_successful_request": ("CU/request", "lower", "cost_total / successful completions in W."),
    "cost_active": ("CU", "lower", "Cost of ACTIVE workers in W (busy + idle)."),
    "cost_idle": ("CU", "lower", "Cost of the unused share of ACTIVE workers' slot capacity in W."),
    "cost_provisioning": ("CU", "lower", "Cost of workers in PROVISIONING/WARMING in W."),
    "cost_spawn": ("CU", "lower", "Fixed spawn charges in W."),
    "cost_draining": ("CU", "lower", "Cost of DRAINING workers in W."),
    "cost_cpu": ("CU", "lower", "Cost attributed to the cpu pool in W."),
    "cost_gpu": ("CU", "lower", "Cost attributed to the gpu pool in W."),
    "cost_quantized": ("CU", "lower", "Cost attributed to the quantized pool in W."),
    "worker_utilization": ("fraction", "none", "Busy slot-seconds / ACTIVE slot-seconds in W (modeled)."),
    "cpu_utilization_modeled": ("fraction", "none", "Modeled compute utilization: slot occupancy of ACTIVE workers (same quantity as worker_utilization; not a hardware CPU reading)."),
    "memory_utilization_modeled": ("fraction", "none", "Mean model-cache occupancy (MB used / MB budget) of ACTIVE workers in W (modeled)."),
    "util_cpu_pool": ("fraction", "none", "Slot utilization of the cpu pool in W."),
    "util_gpu_pool": ("fraction", "none", "Slot utilization of the gpu pool in W."),
    "util_quantized_pool": ("fraction", "none", "Slot utilization of the quantized pool in W."),
    "active_capacity_slots": ("slots", "none", "Mean ACTIVE concurrency slots in W."),
    "provisioning_capacity_slots": ("slots", "none", "Mean slots of workers in PROVISIONING/WARMING in W."),
    "idle_capacity_slots": ("slots", "none", "Mean ACTIVE slots not in use in W."),
    "active_workers_mean": ("workers", "none", "Mean number of ACTIVE workers in W."),
    "active_workers_max": ("workers", "none", "Maximum number of ACTIVE workers in W."),
    "queue_backlog_mean": ("requests", "lower", "Mean total queued requests (1 Hz samples in W)."),
    "queue_backlog_p95": ("requests", "lower", "95th percentile of total queued requests (1 Hz samples in W)."),
    "queue_backlog_max": ("requests", "lower", "Maximum total queued requests (1 Hz samples in W)."),
    "worker_crashes": ("events", "none", "Worker crashes in W (injected; identical schedule for every policy, effect depends on topology)."),
    "worker_failure_rate_per_worker_hour": ("1/worker-hour", "none", "Worker crashes in W / ACTIVE worker-hours in W."),
    "recovery_time_mean_s": ("s", "lower", "Mean time from a crash in W until the pool's ACTIVE worker count is restored (censored at episode end)."),
    "recovery_censored": ("events", "lower", "Crashes in W whose pool never recovered before the end of the simulation."),
    "provisioning_delay_mean_s": ("s", "lower", "Mean spawn-to-ACTIVE time of spawned (non-restart) workers that became ACTIVE."),
    "provisioning_failures": ("events", "lower", "Spawned workers that failed provisioning or timed out (whole episode)."),
    "queue_drain_time_mean_s": ("s", "lower", "Mean time after each burst ends (in W) until total backlog <= 10 (censored at episode end). NaN without bursts."),
    "spawns": ("events", "none", "Spawn actions applied (whole episode)."),
    "terminations": ("events", "none", "Terminate actions applied (whole episode)."),
    "scaling_events": ("events", "none", "spawns + terminations."),
    "scaling_oscillations": ("events", "lower", "Direction reversals (spawn<->terminate) in the same pool within 120 s."),
    "cache_hit_ratio": ("fraction", "higher", "Warm starts / (warm + cold starts) among cohort requests that started service."),
    "cold_starts": ("requests", "lower", "Cohort requests that required a model load."),
    "evictions": ("events", "lower", "Model evictions in W."),
    "quality_degradation_mean": ("fraction", "lower", "Mean quality degradation of successful requests (quantized pool = 0.05)."),
    "share_cpu": ("fraction", "none", "Fraction of cohort requests routed to the cpu pool."),
    "share_gpu": ("fraction", "none", "Fraction of cohort requests routed to the gpu pool."),
    "share_quantized": ("fraction", "none", "Fraction of cohort requests routed to the quantized pool."),
    "router_fallbacks": ("events", "none", "Requests whose chosen pool was ineligible and were re-routed (whole episode)."),
}


def _safe_div(a: float, b: float) -> float:
    return a / b if b > 0 else NAN


def percentile(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q)) if x.size else NAN


def recovery_times(res: SimResult) -> tuple[list[float], int]:
    """Time from each crash (in W) until the pool's ACTIVE count returns to its pre-crash level."""
    ts = res.timeseries
    t = ts["t"]
    times: list[float] = []
    censored = 0
    for ev in res.events:
        if ev["kind"] != "worker_crash" or not (res.warmup_s <= ev["t"] < res.duration_s):
            continue
        series = ts[f"active_workers_{ev['pool']}"]
        i = int(np.searchsorted(t, ev["t"]))
        before = series[i - 1] if i > 0 else series[i]
        after = np.nonzero((t > ev["t"]) & (series >= before))[0]
        if after.size:
            times.append(float(t[after[0]] - ev["t"]))
        else:
            censored += 1
            times.append(float(res.horizon_s - ev["t"]))
    return times, censored


def oscillations(events: list[dict], window_s: float = 120.0) -> int:
    count = 0
    last: dict[str, tuple[str, float]] = {}
    for ev in events:
        if ev["kind"] not in ("spawn", "terminate"):
            continue
        prev = last.get(ev["pool"])
        if prev and prev[0] != ev["kind"] and ev["t"] - prev[1] <= window_s:
            count += 1
        last[ev["pool"]] = (ev["kind"], ev["t"])
    return count


def queue_drain_times(res: SimResult, scenario: dict, threshold: float = 10.0) -> list[float]:
    t = res.timeseries["t"]
    q = res.timeseries["queue_total"]
    out = []
    for _, end in burst_windows(scenario["workload"]):
        if not (res.warmup_s <= end < res.duration_s):
            continue
        idx = np.nonzero((t >= end) & (q <= threshold))[0]
        out.append(float(t[idx[0]] + 1.0 - end) if idx.size else float(res.horizon_s - end))
    return out


def compute_episode_metrics(res: SimResult, scenario: dict) -> dict[str, Any]:
    lo, hi = res.warmup_s, res.duration_s
    span = hi - lo
    arr = res.arrival_s
    st = res.status
    fin = res.finish_s
    cohort = (arr >= lo) & (arr < hi)
    cst = st[cohort]
    n_off = int(cohort.sum())
    succ = cst == ST_SUCCESS
    lat = (fin - arr)[cohort][succ]

    n_success = int(succ.sum())
    n_err = int((cst == ST_FAILED_ERROR).sum())
    n_crash = int((cst == ST_FAILED_CRASH).sum())
    n_tq = int((cst == ST_TIMEOUT_QUEUE).sum())
    n_tl = int((cst == ST_TIMEOUT_LATE).sum())
    n_rej = int((cst == ST_REJECTED).sum())
    n_unf = int((cst == ST_UNFINISHED).sum())

    in_w = (fin >= lo) & (fin < hi)
    completed_w = int((in_w & np.isin(st, (ST_SUCCESS, ST_FAILED_ERROR, ST_TIMEOUT_LATE))).sum())
    success_w = int((in_w & (st == ST_SUCCESS)).sum())
    failed_w = int((in_w & np.isin(st, (ST_FAILED_ERROR, ST_FAILED_CRASH))).sum())
    dropped_w = int((in_w & np.isin(st, (ST_REJECTED, ST_TIMEOUT_QUEUE))).sum())

    ts = res.timeseries
    tw = (ts["t"] >= lo) & (ts["t"] < hi)

    def tsum(k: str) -> float:
        return float(ts[k][tw].sum())

    def tmean(k: str) -> float:
        return float(ts[k][tw].mean()) if tw.any() else NAN

    cost_total = tsum("cost")
    active_slot_s = tsum("active_slots")
    busy_active = sum(tsum(f"busy_{p}") for p in POOLS)
    worker_util = _safe_div(busy_active, active_slot_s)
    worker_hours = tsum("active_workers") / 3600.0
    crashes_w = sum(1 for e in res.events if e["kind"] == "worker_crash" and lo <= e["t"] < hi)
    rec, censored = recovery_times(res)
    ready = [e["ready_delay_s"] for e in res.events if e["kind"] == "worker_active" and not e.get("restart")
             and e["t"] > 0]
    drains = queue_drain_times(res, scenario)
    started = cohort & ~np.isnan(res.start_s)
    cold = np.asarray(res.cold, dtype=bool)[started]
    pools_c = res.pool[cohort]
    degr = np.array([scenario["pools"][p]["quality_degradation"] for p in POOLS])
    succ_pools = pools_c[succ]
    q = ts["queue_total"][tw]
    spawns = sum(1 for e in res.events if e["kind"] == "spawn")
    terms = sum(1 for e in res.events if e["kind"] == "terminate")

    m: dict[str, Any] = {
        "latency_mean_s": float(lat.mean()) if lat.size else NAN,
        "latency_p50_s": percentile(lat, 50),
        "latency_p95_s": percentile(lat, 95),
        "latency_p99_s": percentile(lat, 99),
        "latency_max_s": float(lat.max()) if lat.size else NAN,
        "n_offered": n_off,
        "n_admitted": n_off - n_rej,
        "n_success": n_success,
        "n_failed": n_err + n_crash,
        "n_failed_error": n_err,
        "n_failed_crash": n_crash,
        "n_timeout": n_tq + n_tl,
        "n_timeout_queue": n_tq,
        "n_timeout_late": n_tl,
        "n_rejected": n_rej,
        "n_unfinished": n_unf,
        "offered_rps": n_off / span,
        "admitted_rps": (n_off - n_rej) / span,
        "completed_rps": completed_w / span,
        "successful_rps": success_w / span,
        "failed_rps": failed_w / span,
        "dropped_rps": dropped_w / span,
        "success_rate": _safe_div(n_success, n_off),
        "request_failure_rate": _safe_div(n_err + n_crash, n_off),
        "timeout_rate": _safe_div(n_tq + n_tl, n_off),
        "rejection_rate": _safe_div(n_rej, n_off),
        "cost_total": cost_total,
        "cost_per_request": _safe_div(cost_total, n_off),
        "cost_per_successful_request": _safe_div(cost_total, success_w),
        "cost_active": tsum("cost_active_busy") + tsum("cost_active_idle"),
        "cost_idle": tsum("cost_active_idle"),
        "cost_provisioning": tsum("cost_provisioning"),
        "cost_spawn": tsum("cost_spawn"),
        "cost_draining": tsum("cost_draining"),
        "cost_cpu": tsum("cost_cpu"),
        "cost_gpu": tsum("cost_gpu"),
        "cost_quantized": tsum("cost_quantized"),
        "worker_utilization": worker_util,
        "cpu_utilization_modeled": worker_util,
        "memory_utilization_modeled": tmean("memory_util"),
        "util_cpu_pool": _safe_div(tsum("busy_cpu"), tsum("active_slots_cpu")),
        "util_gpu_pool": _safe_div(tsum("busy_gpu"), tsum("active_slots_gpu")),
        "util_quantized_pool": _safe_div(tsum("busy_quantized"), tsum("active_slots_quantized")),
        "active_capacity_slots": tmean("active_slots"),
        "provisioning_capacity_slots": tmean("provisioning_slots"),
        "idle_capacity_slots": _safe_div(active_slot_s - busy_active, float(tw.sum())),
        "active_workers_mean": tmean("active_workers"),
        "active_workers_max": float(ts["active_workers"][tw].max()) if tw.any() else NAN,
        "queue_backlog_mean": float(q.mean()) if q.size else NAN,
        "queue_backlog_p95": percentile(q, 95),
        "queue_backlog_max": float(q.max()) if q.size else NAN,
        "worker_crashes": crashes_w,
        "worker_failure_rate_per_worker_hour": _safe_div(crashes_w, worker_hours),
        "recovery_time_mean_s": float(np.mean(rec)) if rec else NAN,
        "recovery_censored": censored,
        "provisioning_delay_mean_s": float(np.mean(ready)) if ready else NAN,
        "provisioning_failures": int(res.counters["provisioning_failures"] + res.counters["provisioning_timeouts"]),
        "queue_drain_time_mean_s": float(np.mean(drains)) if drains else NAN,
        "spawns": spawns,
        "terminations": terms,
        "scaling_events": spawns + terms,
        "scaling_oscillations": oscillations(res.events),
        "cache_hit_ratio": _safe_div(float((~cold).sum()), float(cold.size)),
        "cold_starts": int(cold.sum()),
        "evictions": int(tsum("evictions")),
        "quality_degradation_mean": float(degr[succ_pools].mean()) if succ_pools.size else NAN,
        "share_cpu": _safe_div(float((pools_c == 0).sum()), n_off),
        "share_gpu": _safe_div(float((pools_c == 1).sum()), n_off),
        "share_quantized": _safe_div(float((pools_c == 2).sum()), n_off),
        "router_fallbacks": int(res.counters["router_fallbacks"]),
    }
    for k, v in m.items():
        if isinstance(v, float) and math.isinf(v):
            m[k] = NAN
    return m


def downsample_timeseries(res: SimResult, bin_s: int = 5) -> dict[str, list[float]]:
    """Episode time series aggregated to ``bin_s`` bins (sums for counts/costs, means otherwise)."""
    ts = res.timeseries
    n = len(ts["t"])
    nb = int(math.ceil(n / bin_s))
    sums = {"arrivals", "completed", "succeeded", "cost", "cost_spawn", "cost_provisioning", "cost_active_busy",
            "cost_active_idle", "cost_draining", "cost_cpu", "cost_gpu", "cost_quantized", "evictions"}
    out: dict[str, list[float]] = {"t": [float(i * bin_s) for i in range(nb)]}
    for k, v in ts.items():
        if k == "t":
            continue
        vals = []
        for i in range(nb):
            seg = v[i * bin_s:(i + 1) * bin_s]
            vals.append(round(float(seg.sum() if k in sums else seg.mean()), 5))
        out[k] = vals
    return out


def latency_histogram(res: SimResult, lo: float, hi: float) -> dict[str, list[float]]:
    """Log-spaced histogram of successful cohort latencies (for re-deriving approximate quantiles)."""
    cohort = (res.arrival_s >= lo) & (res.arrival_s < hi) & (res.status == ST_SUCCESS)
    lat = (res.finish_s - res.arrival_s)[cohort]
    edges = np.concatenate([[0.0], np.logspace(-2, np.log10(30.0), 60)])
    counts, _ = np.histogram(lat, bins=edges)
    return {"edges_s": [round(float(e), 6) for e in edges], "counts": [int(c) for c in counts]}
