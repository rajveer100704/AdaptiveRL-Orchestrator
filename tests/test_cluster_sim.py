"""Behavioural tests of the cluster simulator: lifecycle, failures, recovery, queues and cache."""

import numpy as np
import pytest

from rl.cluster_sim import (
    ACT_NOOP,
    ACT_SPAWN,
    ACTIVE,
    DRAINING,
    FAILED,
    PROVISIONING,
    ST_FAILED_CRASH,
    ST_REJECTED,
    ST_SUCCESS,
    ST_TIMEOUT_QUEUE,
    TERMINATED,
    WARMING,
    ClusterSimulator,
)
from rl.policies import LeastLoadedRouter, StaticScaler
from rl.scenarios import FailureEvent, generate_trace, load_scenario

CPU, GPU, QUANT = 0, 1, 2


class FixedRouter:
    name = "fixed"

    def __init__(self, pool):
        self.pool = pool

    def reset(self, rng):
        pass

    def choose(self, sim, req, now):
        return self.pool


class ScriptedScaler:
    """Issues the given actions at given ticks, no-op otherwise."""

    name = "scripted"

    def __init__(self, script):
        self.script = script

    def reset(self, rng):
        pass

    def decide(self, sim, now):
        return self.script.get(int(now), [ACT_NOOP] * 3)


def make_sim(overrides=None, router=None, scaler=None, seed=0, events=None):
    base = {"duration_s": 300, "warmup_s": 0, "drain_s": 30, "workload": {"base_rate": 0.0, "rate_profile": []},
            "failures": {"request_error_probability": 0.0, "events": [], "random_crash_rate_per_worker_hour": 0.0}}
    from rl.scenarios import deep_merge

    cfg = load_scenario("reference_lifecycle", deep_merge(base, overrides or {}))
    trace = generate_trace(cfg, seed)
    if events is not None:
        trace.failure_events = events
    return ClusterSimulator(trace, router or LeastLoadedRouter(), scaler or StaticScaler())


def run_until(sim, t_end):
    for t in range(t_end):
        sim.step_tick(t)


def test_reference_lifecycle_provisioning_and_warming_delays():
    sim = make_sim(scaler=ScriptedScaler({10: [ACT_SPAWN, ACT_NOOP, ACT_NOOP]}))
    run_until(sim, 11)
    new = [w for w in sim.workers if w.t_requested == 10.0]
    assert len(new) == 1 and new[0].state == PROVISIONING
    run_until_from(sim, 11, 40)
    assert new[0].state == PROVISIONING  # 30 s provisioning ends at t=40
    sim.step_tick(40)
    assert new[0].state == WARMING
    run_until_from(sim, 41, 55)
    assert new[0].state == WARMING  # 15 s warming ends at t=55
    sim.step_tick(55)
    assert new[0].state == ACTIVE
    ev = [e for e in sim.events if e["kind"] == "worker_active"]
    assert ev and ev[0]["ready_delay_s"] == pytest.approx(45.0)


def run_until_from(sim, t0, t1):
    for t in range(t0, t1):
        sim.step_tick(t)


def test_failed_provisioning_never_becomes_active():
    sim = make_sim({"lifecycle": {"provisioning_failure_probability": 1.0}},
                   scaler=ScriptedScaler({5: [ACT_SPAWN, ACT_NOOP, ACT_NOOP]}))
    run_until(sim, 100)
    new = [w for w in sim.workers if w.t_requested == 5.0][0]
    assert new.state == FAILED and new.t_active is None
    assert sim.counters["provisioning_failures"] == 1


def test_provisioning_timeout_fails_slow_spawns():
    sim = make_sim({"lifecycle": {"provisioning_s": {"dist": "constant", "value": 200}, "provisioning_timeout_s": 60}},
                   scaler=ScriptedScaler({5: [ACT_SPAWN, ACT_NOOP, ACT_NOOP]}))
    run_until(sim, 70)
    new = [w for w in sim.workers if w.t_requested == 5.0][0]
    assert new.state == FAILED and new.fail_reason == "provisioning_timeout"
    assert new.t_end == pytest.approx(65.0)


def test_spawn_cooldown_and_max_workers_are_enforced():
    script = {t: [ACT_SPAWN, ACT_NOOP, ACT_NOOP] for t in range(0, 300)}
    sim = make_sim({"lifecycle": {"max_workers_per_pool": 3}}, scaler=ScriptedScaler(script))
    run_until(sim, 120)
    spawn_times = [e["t"] for e in sim.events if e["kind"] == "spawn" and e["pool"] == "cpu"]
    assert all(b - a >= 30 for a, b in zip(spawn_times, spawn_times[1:], strict=False))
    nonterminal = [w for w in sim.workers if w.pool == CPU and w.state not in (FAILED, TERMINATED)]
    assert len(nonterminal) == 3


def test_provisioning_outcomes_are_common_random_numbers():
    cfg = {"lifecycle": {"provisioning_s": {"dist": "lognormal", "median": 60, "sigma": 0.5, "max": 400}}}
    a = make_sim(cfg, scaler=ScriptedScaler({1: [ACT_SPAWN, ACT_NOOP, ACT_NOOP]}))
    b = make_sim(cfg, scaler=ScriptedScaler({50: [ACT_SPAWN, ACT_NOOP, ACT_NOOP]}))
    run_until(a, 2)
    run_until(b, 51)
    da = [e["provisioning_delay_s"] for e in a.events if e["kind"] == "spawn"][0]
    db = [e["provisioning_delay_s"] for e in b.events if e["kind"] == "spawn"][0]
    assert da == db  # the first spawn of a pool gets the same draw whoever issues it and whenever


def test_crash_fails_inflight_requests_and_excludes_worker_from_dispatch():
    ev = [FailureEvent(time_s=100.0, kind="crash", pool="cpu", count=1, selector=0.0)]
    sim = make_sim({"workload": {"base_rate": 15.0}, "failures": {"auto_restart": False}},
                   router=FixedRouter(CPU), events=ev)
    run_until(sim, 100)
    cpu = [w for w in sim.workers if w.pool == CPU][0]
    inflight = [int(i[0]) for i in cpu.inflight]
    sim.step_tick(100)
    assert cpu.state == FAILED
    assert all(sim.status[r] == ST_FAILED_CRASH for r in inflight)
    assert cpu not in sim.alive_active(CPU)
    # requests arriving after the crash are never started on the dead worker
    later = np.nonzero(sim.arrival >= 100.0)[0]
    assert np.all(np.isnan(sim.start[later[:20]]))


def test_crash_is_detected_only_after_heartbeat_timeout():
    ev = [FailureEvent(time_s=100.0, kind="crash", pool="gpu", count=1, selector=0.0)]
    sim = make_sim({"failures": {"auto_restart": False}}, events=ev)
    run_until(sim, 101)
    assert GPU in sim.eligible_pools(101.0)  # still believed healthy: last heartbeat was at t=100
    run_until_from(sim, 101, 116)
    assert GPU not in sim.eligible_pools(116.0)  # > 15 s since the last heartbeat
    assert sim.eligible_pools(116.0) == [CPU, QUANT]


def test_queue_requests_time_out_when_pool_has_no_live_worker():
    ev = [FailureEvent(time_s=50.0, kind="crash", pool="cpu", count=1, selector=0.0)]
    sim = make_sim({"workload": {"base_rate": 5.0}, "failures": {"auto_restart": False}},
                   router=FixedRouter(CPU), events=ev)
    res = sim.run()
    stranded = (res.arrival_s > 51) & (res.arrival_s < 60)
    assert np.all(res.status[stranded] == ST_TIMEOUT_QUEUE)
    assert np.allclose(res.finish_s[stranded] - res.arrival_s[stranded], 5.0)


def test_auto_restart_recovers_capacity_with_cold_cache():
    ev = [FailureEvent(time_s=100.0, kind="crash", pool="cpu", count=1, selector=0.0)]
    sim = make_sim({"workload": {"base_rate": 5.0}, "failures": {"auto_restart": True, "restart_delay_s": 10}},
                   router=FixedRouter(CPU), events=ev)
    res = sim.run()
    cpu_workers = [w for w in sim.workers if w.pool == CPU]
    assert len(cpu_workers) == 2 and cpu_workers[1].is_restart
    assert cpu_workers[1].t_active == pytest.approx(125.0)  # 10 s restart + 15 s warming
    t = res.timeseries["t"]
    a = res.timeseries["active_workers_cpu"]
    assert a[t == 110][0] == 0 and a[t == 130][0] == 1
    first_after = np.nonzero(res.arrival_s >= 125.0)[0][0]
    assert res.cold[first_after]  # restarted worker starts with an empty model cache
    assert res.status[np.nonzero(res.arrival_s >= 130.0)[0][:20]].tolist() == [ST_SUCCESS] * 20


def test_stall_delays_inflight_work_and_recovers():
    ev = [FailureEvent(time_s=100.0, kind="stall", pool="quantized", count=1, duration_s=40.0, selector=0.0)]
    sim = make_sim({"workload": {"base_rate": 4.0}}, router=FixedRouter(QUANT), events=ev)
    run_until(sim, 100)
    q = [w for w in sim.workers if w.pool == QUANT][0]
    before = {int(i[0]): i[2] for i in q.inflight}
    sim.step_tick(100)
    for item in q.inflight:
        if int(item[0]) in before:
            assert item[2] == pytest.approx(before[int(item[0])] + 40.0)
    run_until_from(sim, 101, 120)
    assert QUANT not in sim.eligible_pools(120.0)  # heartbeats stopped during the stall
    run_until_from(sim, 120, 150)
    assert QUANT in sim.eligible_pools(150.0) and q.state == ACTIVE  # recovered after the stall


def test_correlated_crash_takes_down_whole_pool_and_router_avoids_it():
    ev = [FailureEvent(time_s=60.0, kind="correlated_crash", pool="gpu", fraction=1.0, selector=0.3)]
    sim = make_sim({"pools": {"gpu": {"initial_workers": 3}}, "workload": {"base_rate": 10.0},
                    "failures": {"auto_restart": False}}, events=ev)
    res = sim.run()
    assert sum(1 for e in res.events if e["kind"] == "worker_crash" and e["pool"] == "gpu") == 3
    after_detect = (res.arrival_s > 80) & (res.arrival_s < 300)
    assert not np.any(res.pool[after_detect] == GPU)


def test_repeated_failures_each_trigger_recovery():
    ev = [FailureEvent(time_s=t, kind="crash", pool="cpu", count=1, selector=0.0) for t in (60.0, 120.0, 180.0)]
    sim = make_sim({"failures": {"auto_restart": True, "restart_delay_s": 5}}, events=ev)
    res = sim.run()
    crashes = [e for e in res.events if e["kind"] == "worker_crash"]
    assert len(crashes) == 3
    assert res.timeseries["active_workers_cpu"][-1] == 1


def test_failure_event_without_active_worker_is_recorded_as_skipped():
    ev = [FailureEvent(time_s=10.0, kind="crash", pool="gpu", count=1, selector=0.0)]
    sim = make_sim({"pools": {"gpu": {"initial_workers": 0}}}, events=ev)
    sim.run()
    assert sim.counters["failure_events_skipped"] == 1


def test_burst_during_provisioning_queues_then_drains_when_capacity_arrives():
    overrides = {"pools": {"gpu": {"initial_workers": 0}, "quantized": {"initial_workers": 0}},
                 "workload": {"base_rate": 15.0, "rate_profile": [
                     {"type": "burst", "start_s": 100, "duration_s": 40, "multiplier": 3.0}]}}
    sim = make_sim(overrides, router=FixedRouter(CPU),
                   scaler=ScriptedScaler({95: [ACT_SPAWN, ACT_NOOP, ACT_NOOP]}))
    res = sim.run()
    t = res.timeseries["t"]
    q = res.timeseries["queue_cpu"]
    assert q[(t >= 110) & (t < 140)].max() > 50  # backlog while the new worker is still provisioning
    assert res.timeseries["active_workers_cpu"][t == 141][0] == 2  # 95 + 45 s
    assert q[(t >= 160) & (t < 200)].max() < 10  # drained after capacity arrived


def test_bounded_queue_rejects_when_full():
    sim = make_sim({"request": {"max_queue_per_pool": 5}, "workload": {"base_rate": 200.0},
                    "pools": {"cpu": {"slots": 1}}}, router=FixedRouter(CPU))
    res = sim.run()
    assert (res.status == ST_REJECTED).sum() > 0
    assert res.timeseries["queue_cpu"].max() <= 5


def test_draining_worker_finishes_inflight_then_terminates():
    sim = make_sim({"workload": {"base_rate": 5.0}}, router=FixedRouter(CPU),
                   scaler=ScriptedScaler({100: [0, ACT_NOOP, ACT_NOOP]}))
    run_until(sim, 100)
    cpu = [w for w in sim.workers if w.pool == CPU][0]
    inflight = [int(i[0]) for i in cpu.inflight]
    sim.step_tick(100)
    assert cpu.state in (DRAINING, TERMINATED)
    run_until_from(sim, 101, 110)
    assert cpu.state == TERMINATED
    assert all(sim.status[r] == ST_SUCCESS for r in inflight if sim.trace.error_u[r] >= sim.err_p)


def test_lru_cache_eviction_and_cold_starts():
    # cpu worker holds 8000 MB: medium (3000) + large (7000) cannot coexist
    sim = make_sim({"workload": {"base_rate": 2.0, "popularity": {"model_tiny": 0.0, "model_medium": 0.5,
                                                                  "model_large": 0.5, "default": 0.0}}},
                   router=FixedRouter(CPU))
    res = sim.run()
    assert sim.counters["evictions"] > 0
    assert res.cold.sum() == sim.counters["cold_starts"]
    for w in sim.workers:
        assert w.cache_mb <= w.memory_mb


def test_capacity_gpu_cache_holds_all_models():
    sim = make_sim({"workload": {"base_rate": 5.0}}, router=FixedRouter(GPU))
    res = sim.run()
    assert res.cold.sum() <= 4  # one cold load per model on the 16 GB GPU worker
