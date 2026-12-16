"""Unit tests for the canonical metric definitions, built on hand-constructed SimResults."""

import math

import numpy as np
import pytest

from evaluation.metrics import METRIC_DEFINITIONS, compute_episode_metrics, oscillations, recovery_times
from rl.cluster_sim import (
    ST_FAILED_CRASH,
    ST_FAILED_ERROR,
    ST_REJECTED,
    ST_SUCCESS,
    ST_TIMEOUT_LATE,
    ST_TIMEOUT_QUEUE,
    SimResult,
)
from rl.scenarios import load_scenario

SCEN = load_scenario("reference_lifecycle", {"duration_s": 100, "warmup_s": 0, "drain_s": 10,
                                             "workload": {"rate_profile": []}})


def make_result(arrival, status, finish, start=None, pool=None, cold=None, events=None, ts_over=None,
                warmup=0.0, duration=100.0):
    n = len(arrival)
    arrival = np.asarray(arrival, dtype=float)
    T = int(duration + 10)
    ts = {k: np.zeros(T) for k in (
        "arrivals", "queue_total", "busy_slots", "active_slots", "provisioning_slots", "active_workers",
        "pending_workers", "cost", "cost_spawn", "cost_provisioning", "cost_active_busy", "cost_active_idle",
        "cost_draining", "cost_cpu", "cost_gpu", "cost_quantized", "memory_util", "eligible_pools", "completed",
        "succeeded", "evictions", "active_workers_cpu", "active_workers_gpu", "active_workers_quantized",
        "active_slots_cpu", "active_slots_gpu", "active_slots_quantized", "busy_cpu", "busy_gpu", "busy_quantized",
        "queue_cpu", "queue_gpu", "queue_quantized")}
    ts["t"] = np.arange(T, dtype=float)
    for k, v in (ts_over or {}).items():
        ts[k] = np.asarray(v, dtype=float)
    return SimResult(
        scenario_name="test", duration_s=duration, warmup_s=warmup, horizon_s=float(T),
        arrival_s=arrival, model_idx=np.zeros(n, dtype=np.int8), status=np.asarray(status, dtype=np.int8),
        pool=np.asarray(pool if pool is not None else [0] * n, dtype=np.int8),
        start_s=np.asarray(start if start is not None else arrival, dtype=float),
        finish_s=np.asarray(finish, dtype=float), cold=np.asarray(cold if cold is not None else [False] * n),
        timeseries=ts, events=events or [], workers=[],
        counters={"provisioning_failures": 0, "provisioning_timeouts": 0, "router_fallbacks": 0},
        cost={}, cost_by_pool={},
    )


def test_every_reported_metric_is_defined():
    res = make_result([1.0], [ST_SUCCESS], [1.5])
    m = compute_episode_metrics(res, SCEN)
    undefined = [k for k in m if k not in METRIC_DEFINITIONS and not k.startswith("n_")]
    assert undefined == []


def test_latency_percentiles_use_all_successful_samples():
    arrival = np.arange(100) * 1.0
    lat = np.linspace(0.1, 1.0, 100)
    res = make_result(arrival, [ST_SUCCESS] * 100, arrival + lat)
    m = compute_episode_metrics(res, SCEN)
    assert m["latency_p95_s"] == pytest.approx(np.percentile(lat, 95))
    assert m["latency_p50_s"] == pytest.approx(np.median(lat))
    assert m["latency_p99_s"] == pytest.approx(np.percentile(lat, 99))
    assert m["latency_mean_s"] == pytest.approx(lat.mean())


def test_failed_and_timed_out_requests_are_excluded_from_latency_and_counted_separately():
    arrival = [1, 2, 3, 4, 5, 6]
    status = [ST_SUCCESS, ST_FAILED_ERROR, ST_FAILED_CRASH, ST_TIMEOUT_QUEUE, ST_TIMEOUT_LATE, ST_REJECTED]
    finish = [1.2, 2.5, 3.1, 9, 10, 6]
    m = compute_episode_metrics(make_result(arrival, status, finish), SCEN)
    assert m["latency_max_s"] == pytest.approx(0.2)
    assert (m["n_success"], m["n_failed"], m["n_timeout"], m["n_rejected"]) == (1, 2, 2, 1)
    assert m["success_rate"] == pytest.approx(1 / 6)
    assert m["n_admitted"] == 5


def test_successful_throughput_counts_completions_not_offered_load():
    # 50 arrivals, only 10 succeed: throughput must reflect 10 completions, not 50 offered.
    arrival = np.linspace(0, 99, 50)
    status = [ST_SUCCESS] * 10 + [ST_TIMEOUT_QUEUE] * 40
    finish = list(arrival[:10] + 0.3) + list(arrival[10:] + 5)
    m = compute_episode_metrics(make_result(arrival, status, finish), SCEN)
    assert m["offered_rps"] == pytest.approx(50 / 100)
    assert m["successful_rps"] == pytest.approx(10 / 100)
    assert m["successful_rps"] < m["offered_rps"]


def test_throughput_window_excludes_completions_after_window():
    m = compute_episode_metrics(make_result([98.0, 99.5], [ST_SUCCESS, ST_SUCCESS], [99.0, 100.4]), SCEN)
    assert m["successful_rps"] == pytest.approx(1 / 100)
    assert m["n_success"] == 2  # cohort still counts the late finisher


def test_warmup_requests_are_excluded():
    res = make_result([5.0, 50.0], [ST_SUCCESS, ST_SUCCESS], [9.0, 50.1], warmup=20.0)
    m = compute_episode_metrics(res, SCEN)
    assert m["n_offered"] == 1 and m["latency_max_s"] == pytest.approx(0.1)


def test_no_successes_gives_nan_latency_and_cost_per_success():
    m = compute_episode_metrics(make_result([1.0], [ST_TIMEOUT_QUEUE], [6.0]), SCEN)
    assert math.isnan(m["latency_p95_s"])
    assert math.isnan(m["cost_per_successful_request"])
    assert m["success_rate"] == 0.0


def test_empty_episode_does_not_crash():
    m = compute_episode_metrics(make_result([], [], []), SCEN)
    assert m["n_offered"] == 0 and math.isnan(m["success_rate"])


def test_cost_metrics_sum_window_components():
    T = 110
    cost = np.ones(T) * 0.5
    res = make_result([1.0, 2.0], [ST_SUCCESS, ST_SUCCESS], [1.5, 2.5],
                      ts_over={"cost": cost, "cost_active_idle": np.ones(T) * 0.2, "cost_active_busy": np.ones(T) * 0.3})
    m = compute_episode_metrics(res, SCEN)
    assert m["cost_total"] == pytest.approx(50.0)  # 100 s window, ticks after duration excluded
    assert m["cost_per_successful_request"] == pytest.approx(25.0)
    assert m["cost_per_request"] == pytest.approx(25.0)
    assert m["cost_idle"] == pytest.approx(20.0)
    assert m["cost_active"] == pytest.approx(50.0)


def test_utilization_is_busy_over_active_slot_seconds():
    T = 110
    res = make_result([1.0], [ST_SUCCESS], [1.5], ts_over={
        "active_slots": np.full(T, 10.0), "active_slots_cpu": np.full(T, 10.0), "busy_cpu": np.full(T, 4.0)})
    m = compute_episode_metrics(res, SCEN)
    assert m["worker_utilization"] == pytest.approx(0.4)
    assert m["util_cpu_pool"] == pytest.approx(0.4)
    assert math.isnan(m["util_gpu_pool"])  # no gpu capacity -> undefined, not 0
    assert m["idle_capacity_slots"] == pytest.approx(6.0)


def test_cache_hit_ratio_from_started_requests():
    m = compute_episode_metrics(make_result([1, 2, 3, 4], [ST_SUCCESS] * 4, [1.1, 2.1, 3.1, 4.1],
                                            cold=[True, False, False, False]), SCEN)
    assert m["cache_hit_ratio"] == pytest.approx(0.75)
    assert m["cold_starts"] == 1


def test_oscillation_counting():
    ev = [{"kind": "spawn", "pool": "cpu", "t": 10}, {"kind": "terminate", "pool": "cpu", "t": 50},
          {"kind": "spawn", "pool": "cpu", "t": 300}, {"kind": "spawn", "pool": "gpu", "t": 310},
          {"kind": "terminate", "pool": "gpu", "t": 320}]
    assert oscillations(ev) == 2  # cpu reversal at 50 and gpu reversal at 320; cpu 50->300 too far apart


def test_recovery_time_and_censoring():
    T = 110
    aw = np.ones(T)
    aw[30:45] = 0  # crash at 30, back at 45
    aw[80:] = 0  # crash at 80, never back
    ev = [{"kind": "worker_crash", "pool": "cpu", "t": 30.0}, {"kind": "worker_crash", "pool": "cpu", "t": 80.0}]
    res = make_result([1.0], [ST_SUCCESS], [1.2], events=ev, ts_over={"active_workers_cpu": aw})
    times, censored = recovery_times(res)
    assert times[0] == pytest.approx(15.0)
    assert censored == 1 and times[1] == pytest.approx(110 - 80)


def test_route_shares_and_quality_degradation():
    m = compute_episode_metrics(make_result([1, 2, 3, 4], [ST_SUCCESS] * 4, [1.1, 2.1, 3.1, 4.1], pool=[0, 1, 2, 2]),
                                SCEN)
    assert (m["share_cpu"], m["share_gpu"], m["share_quantized"]) == (0.25, 0.25, 0.5)
    assert m["quality_degradation_mean"] == pytest.approx(0.025)
