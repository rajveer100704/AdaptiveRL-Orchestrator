"""Canonical cluster simulator for policy evaluation (``cluster-sim-v1``).

This is the single simulator used by the experiment runner, the policy regression pipeline
and the v2 Gymnasium environment. It extends the modelling ideas of the two v1 training
environments (``rl/environment.py`` and ``rl/capacity_environment.py``) into one model:

* three heterogeneous pools (cpu, gpu, quantized) with per-pool shared FIFO queues, mirroring
  the Redis Streams consumer-group design of the gateway (any live worker in a pool can take
  the next message of that pool's stream);
* per-worker concurrency slots, service time = base + complexity * k, plus model load time on
  a cache miss; per-worker LRU model caches with the same model sizes as the v1 envs;
* worker lifecycle PROVISIONING -> WARMING -> ACTIVE -> DRAINING -> TERMINATED, with FAILED
  for crashes and failed provisioning; restarts go back through a restart delay and warming;
* heartbeat-based failure detection: a crashed or stalled worker stays visible to the control
  plane until ``heartbeat_timeout_s`` has elapsed since its last heartbeat;
* request timeouts (gateway timeout), bounded queues (backpressure rejection), request errors;
* cost accounting in modeled cost units.

Time advances in 1-second ticks; within a tick, every arrival is routed at its exact arrival
time after all queued work that could start before it has been dispatched, so routers observe
up-to-date queue depths. Given a trace and deterministic (or seeded) policies, a run is fully
deterministic.
"""

from __future__ import annotations

import math
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from rl.scenarios import MODEL_ORDER, POOLS, ScenarioTrace

SIM_VERSION = "cluster-sim-v1"

# Worker states (same names as shared.schemas.WorkerState, plus FAILED).
PROVISIONING = "PROVISIONING"
WARMING = "WARMING"
ACTIVE = "ACTIVE"
DRAINING = "DRAINING"
TERMINATED = "TERMINATED"
FAILED = "FAILED"

# Request status codes.
ST_PENDING = 0
ST_SUCCESS = 1
ST_FAILED_ERROR = 2
ST_FAILED_CRASH = 3
ST_TIMEOUT_QUEUE = 4
ST_TIMEOUT_LATE = 5
ST_REJECTED = 6
ST_UNFINISHED = 7
STATUS_NAMES = {
    ST_PENDING: "pending",
    ST_SUCCESS: "success",
    ST_FAILED_ERROR: "failed_error",
    ST_FAILED_CRASH: "failed_crash",
    ST_TIMEOUT_QUEUE: "timeout_queue",
    ST_TIMEOUT_LATE: "timeout_late",
    ST_REJECTED: "rejected",
    ST_UNFINISHED: "unfinished",
}

# Capacity action encoding, identical to rl/capacity_environment.py.
ACT_TERMINATE, ACT_NOOP, ACT_SPAWN = 0, 1, 2


class Router(Protocol):
    name: str

    def reset(self, rng: np.random.Generator) -> None: ...

    def choose(self, sim: ClusterSimulator, req: int, now: float) -> int: ...


class Scaler(Protocol):
    name: str

    def reset(self, rng: np.random.Generator) -> None: ...

    def decide(self, sim: ClusterSimulator, now: float) -> list[int]: ...


class Worker:
    __slots__ = (
        "wid", "pool", "order", "state", "slots", "slot_free", "inflight", "cache", "cache_mb",
        "memory_mb", "stalled_until", "last_hb", "timer_end", "fail_provisioning",
        "fail_reason", "t_requested", "t_active", "t_end", "is_restart", "busy_s", "tick_busy",
    )

    def __init__(self, wid: str, pool: int, order: int, slots: int, memory_mb: float, now: float):
        self.wid = wid
        self.pool = pool
        self.order = order
        self.state = PROVISIONING
        self.slots = slots
        self.slot_free = np.full(slots, -np.inf)
        self.inflight: list[list[float]] = []  # [req, start, finish]
        self.cache: OrderedDict[int, float] = OrderedDict()  # model -> ready_at
        self.cache_mb = 0.0
        self.memory_mb = memory_mb
        self.stalled_until = -np.inf
        self.last_hb = -np.inf
        self.timer_end = now
        self.fail_provisioning = False
        self.fail_reason = ""
        self.t_requested = now
        self.t_active: float | None = None
        self.t_end: float | None = None
        self.is_restart = False
        self.busy_s = 0.0
        self.tick_busy = 0.0


@dataclass
class SimResult:
    scenario_name: str
    duration_s: float
    warmup_s: float
    horizon_s: float
    arrival_s: np.ndarray
    model_idx: np.ndarray
    status: np.ndarray
    pool: np.ndarray
    start_s: np.ndarray
    finish_s: np.ndarray
    cold: np.ndarray
    timeseries: dict[str, np.ndarray]
    events: list[dict]
    workers: list[dict]
    counters: dict[str, float]
    cost: dict[str, float]
    cost_by_pool: dict[str, float]
    pool_slots: dict[str, int] = field(default_factory=dict)


class ClusterSimulator:
    def __init__(self, trace: ScenarioTrace, router: Router, scaler: Scaler):
        self.trace = trace
        cfg = trace.scenario
        self.cfg = cfg
        self.router = router
        self.scaler = scaler
        self.duration = int(cfg["duration_s"])
        self.horizon = self.duration + int(cfg.get("drain_s", 0))
        self.warmup = float(cfg["warmup_s"])

        self.pcfg = [cfg["pools"][p] for p in POOLS]
        self.lc = cfg["lifecycle"]
        self.timeout = float(cfg["request"]["timeout_s"])
        self.max_queue = int(cfg["request"]["max_queue_per_pool"])
        self.hb_interval = float(self.lc["heartbeat_interval_s"])
        self.hb_timeout = float(self.lc["heartbeat_timeout_s"])
        self.model_size = np.array([cfg["models"][m]["size_mb"] for m in MODEL_ORDER], dtype=float)
        self.model_load = np.array([cfg["models"][m]["load_time_s"] for m in MODEL_ORDER], dtype=float) * float(
            self.lc.get("cold_start_multiplier", 1.0)
        )
        self.fcfg = cfg.get("failures", {})
        self.err_p = float(self.fcfg.get("request_error_probability", 0.0))
        self.decision_interval = int(cfg.get("control", {}).get("decision_interval_s", 1))

        n = trace.n_requests
        self.arrival = trace.arrival_s
        self.req_model = trace.model_idx
        self.req_cx = trace.complexity
        self.status = np.zeros(n, dtype=np.int8)
        self.req_pool = np.full(n, -1, dtype=np.int8)
        self.start = np.full(n, np.nan)
        self.finish = np.full(n, np.nan)
        self.cold = np.zeros(n, dtype=bool)

        self.queues: list[deque[int]] = [deque() for _ in POOLS]
        self.workers: list[Worker] = []
        self.spawn_count = [0, 0, 0]
        self.last_spawn = [-math.inf, -math.inf, -math.inf]
        self.events: list[dict] = []
        self.counters: dict[str, float] = {
            "evictions": 0, "cold_starts": 0, "warm_hits": 0, "spawns": 0, "terminations": 0,
            "spawns_blocked": 0, "provisioning_failures": 0, "provisioning_timeouts": 0,
            "worker_crashes": 0, "worker_stalls": 0, "restarts": 0, "router_fallbacks": 0,
            "failure_events_skipped": 0,
        }
        self.cost = {"spawn": 0.0, "provisioning": 0.0, "active_busy": 0.0, "active_idle": 0.0, "draining": 0.0}
        self.cost_by_pool = {p: 0.0 for p in POOLS}
        self._ts: dict[str, list[float]] = {
            k: [] for k in (
                "t", "arrivals", "queue_total", "queue_cpu", "queue_gpu", "queue_quantized",
                "busy_slots", "active_slots", "provisioning_slots", "active_workers",
                "pending_workers", "cost", "cost_spawn", "cost_provisioning", "cost_active_busy",
                "cost_active_idle", "cost_draining", "cost_cpu", "cost_gpu", "cost_quantized",
                "memory_util", "eligible_pools", "completed", "succeeded", "evictions",
                "active_workers_cpu", "active_workers_gpu", "active_workers_quantized",
                "active_slots_cpu", "active_slots_gpu", "active_slots_quantized",
                "busy_cpu", "busy_gpu", "busy_quantized",
            )
        }
        self._tick_evictions = 0
        self._tick_spawn_cost = [0.0, 0.0, 0.0]
        self._fail_idx = 0
        self._next_req = 0
        self._order = 0

        rng = np.random.default_rng(trace.seeds.policy_seed)
        self.policy_rng = rng
        router.reset(np.random.default_rng(rng.integers(2**32)))
        scaler.reset(np.random.default_rng(rng.integers(2**32)))

        for pi, pc in enumerate(self.pcfg):
            for _ in range(int(pc["initial_workers"])):
                w = self._new_worker(pi, 0.0)
                w.state = ACTIVE
                w.t_active = 0.0
                w.last_hb = 0.0

    # ------------------------------------------------------------------ helpers
    def _new_worker(self, pool: int, now: float) -> Worker:
        pc = self.pcfg[pool]
        w = Worker(f"{POOLS[pool]}-{self._order:03d}", pool, self._order, int(pc["slots"]), float(pc["memory_mb"]), now)
        self._order += 1
        self.workers.append(w)
        return w

    def _event(self, t: float, kind: str, pool: int, worker: str | None = None, **extra) -> None:
        ev = {"t": round(float(t), 3), "kind": kind, "pool": POOLS[pool]}
        if worker is not None:
            ev["worker"] = worker
        ev.update(extra)
        self.events.append(ev)

    def alive_active(self, pool: int) -> list[Worker]:
        """Workers that can take new work (ACTIVE and not crashed). Stalled workers included."""
        return [w for w in self.workers if w.pool == pool and w.state == ACTIVE]

    def visible_active(self, pool: int, now: float) -> list[Worker]:
        """Workers the control plane believes are ACTIVE (includes undetected crashes)."""
        out = []
        for w in self.workers:
            if w.pool != pool:
                continue
            if w.state == ACTIVE or (w.state == FAILED and w.t_active is not None
                                     and now - w.last_hb <= self.hb_timeout and w.fail_reason == "crash"):
                out.append(w)
        return out

    def healthy(self, w: Worker, now: float) -> bool:
        return now - w.last_hb <= self.hb_timeout

    def eligible_pools(self, now: float) -> list[int]:
        """Pools with at least one worker whose heartbeat is fresh (as gateway health checks see it)."""
        return [p for p in range(len(POOLS)) if any(self.healthy(w, now) for w in self.visible_active(p, now))]

    def pending_workers(self, pool: int) -> list[Worker]:
        return [w for w in self.workers if w.pool == pool and w.state in (PROVISIONING, WARMING)]

    def queue_len(self, pool: int) -> int:
        return len(self.queues[pool])

    def pool_load(self, pool: int, now: float) -> tuple[int, int]:
        """(busy slots, total slots) over visible ACTIVE workers at time ``now``."""
        busy = 0
        total = 0
        for w in self.visible_active(pool, now):
            total += w.slots
            if w.state == ACTIVE:
                busy += int(np.count_nonzero(w.slot_free > now))
        return busy, total

    def pool_warm(self, pool: int, model: int, now: float) -> bool:
        return any(model in w.cache for w in self.visible_active(pool, now))

    # ------------------------------------------------------------------ dispatch
    def _advance(self, pool: int, until: float) -> None:
        q = self.queues[pool]
        if not q:
            return
        ws = self.alive_active(pool)
        while q:
            r = q[0]
            a = self.arrival[r]
            m = int(self.req_model[r])
            best = None
            for w in ws:
                j = int(np.argmin(w.slot_free))
                s = max(w.slot_free[j], w.stalled_until, a)
                key = (s, 0 if m in w.cache else 1, w.order)
                if best is None or key < best[0]:
                    best = (key, w, j)
            if best is None:
                break
            s = best[0][0]
            if s >= until:
                break
            q.popleft()
            if s > a + self.timeout:
                self.status[r] = ST_TIMEOUT_QUEUE
                self.finish[r] = a + self.timeout
                continue
            self._start(r, best[1], best[2], s)

    def _start(self, r: int, w: Worker, j: int, s: float) -> None:
        m = int(self.req_model[r])
        ready = w.cache.get(m)
        if ready is not None:
            w.cache.move_to_end(m)
            svc_start = max(s, ready)
            self.counters["warm_hits"] += 1
        else:
            size = self.model_size[m]
            while w.cache_mb + size > w.memory_mb and w.cache:
                ev_m, _ = w.cache.popitem(last=False)
                w.cache_mb -= self.model_size[ev_m]
                self.counters["evictions"] += 1
                self._tick_evictions += 1
            w.cache[m] = s + self.model_load[m]
            w.cache_mb += size
            svc_start = s + self.model_load[m]
            self.cold[r] = True
            self.counters["cold_starts"] += 1
        pc = self.pcfg[w.pool]
        fin = svc_start + float(pc["base_service_s"]) + float(pc["complexity_service_s"]) * float(self.req_cx[r])
        w.slot_free[j] = fin
        w.inflight.append([r, s, fin])
        self.start[r] = s

    def _finalize(self, t0: float, t1: float) -> tuple[float, int, int]:
        """Complete in-flight work finishing before t1; returns (busy seconds in [t0,t1), completed, succeeded)."""
        busy_total = 0.0
        completed = 0
        succeeded = 0
        for w in self.workers:
            w.tick_busy = 0.0
            if not w.inflight:
                continue
            keep = []
            for item in w.inflight:
                r, s, f = int(item[0]), item[1], item[2]
                ov = min(f, t1) - max(s, t0)
                if ov > 0:
                    busy_total += ov
                    w.busy_s += ov
                    w.tick_busy += ov
                if f <= t1:
                    self.finish[r] = f
                    completed += 1
                    if self.trace.error_u[r] < self.err_p:
                        self.status[r] = ST_FAILED_ERROR
                    elif f - self.arrival[r] > self.timeout:
                        self.status[r] = ST_TIMEOUT_LATE
                    else:
                        self.status[r] = ST_SUCCESS
                        succeeded += 1
                else:
                    keep.append(item)
            w.inflight = keep
        return busy_total, completed, succeeded

    def _expire_queue(self, pool: int, until: float) -> None:
        q = self.queues[pool]
        while q and self.arrival[q[0]] + self.timeout <= until:
            r = q.popleft()
            self.status[r] = ST_TIMEOUT_QUEUE
            self.finish[r] = self.arrival[r] + self.timeout

    # ------------------------------------------------------------------ failures
    def _select(self, pool: int, selector: float, k: int) -> list[Worker]:
        ws = sorted(self.alive_active(pool), key=lambda w: w.order)
        if not ws:
            return []
        i0 = int(selector * len(ws)) % len(ws)
        return [ws[(i0 + i) % len(ws)] for i in range(min(k, len(ws)))]

    def crash(self, w: Worker, t: float, reason: str = "crash") -> None:
        for item in w.inflight:
            r = int(item[0])
            self.status[r] = ST_FAILED_CRASH
            self.finish[r] = t
        w.inflight = []
        w.slot_free[:] = -np.inf
        w.state = FAILED
        w.fail_reason = reason
        w.t_end = t
        self.counters["worker_crashes"] += 1
        self._event(t, "worker_crash", w.pool, w.wid, reason=reason)
        if self.fcfg.get("auto_restart", False):
            nw = self._new_worker(w.pool, t)
            nw.is_restart = True
            nw.timer_end = t + float(self.fcfg.get("restart_delay_s", 10))
            self.counters["restarts"] += 1
            self._event(t, "worker_restart_scheduled", w.pool, nw.wid, replaces=w.wid)

    def stall(self, w: Worker, t: float, duration: float) -> None:
        """Freeze a worker for ``duration`` seconds: no heartbeats, no progress on in-flight work."""
        end = max(w.stalled_until, t) + duration
        shift = duration
        for item in w.inflight:
            if item[2] > t:
                item[2] += shift
        w.slot_free = np.where(w.slot_free > t, w.slot_free + shift, w.slot_free)
        w.stalled_until = end
        self.counters["worker_stalls"] += 1
        self._event(t, "worker_stall", w.pool, w.wid, until=round(end, 3))

    def _apply_failures(self, t: float) -> None:
        evs = self.trace.failure_events
        while self._fail_idx < len(evs) and evs[self._fail_idx].time_s <= t:
            ev = evs[self._fail_idx]
            self._fail_idx += 1
            pool = POOLS.index(ev.pool)
            if ev.kind in ("crash", "random_crash"):
                targets = self._select(pool, ev.selector, ev.count)
                for w in targets:
                    self.crash(w, t, reason="crash")
            elif ev.kind == "correlated_crash":
                n_alive = len(self.alive_active(pool))
                targets = self._select(pool, ev.selector, int(math.ceil(ev.fraction * n_alive)))
                for w in targets:
                    self.crash(w, t, reason="crash")
                if targets:
                    self._event(t, "correlated_failure", pool, count=len(targets))
            elif ev.kind == "stall":
                targets = self._select(pool, ev.selector, ev.count)
                for w in targets:
                    self.stall(w, t, ev.duration_s)
            else:  # pragma: no cover - validated in scenarios
                raise ValueError(ev.kind)
            if not targets:
                self.counters["failure_events_skipped"] += 1
                self._event(t, "failure_event_skipped", pool, reason=f"no ACTIVE worker for {ev.kind}")

    # ------------------------------------------------------------------ lifecycle
    def _lifecycle(self, t: float) -> None:
        for w in list(self.workers):
            if w.state == PROVISIONING and w.timer_end <= t:
                if w.fail_provisioning:
                    w.state = FAILED
                    w.t_end = t
                    if w.fail_reason == "provisioning_timeout":
                        self.counters["provisioning_timeouts"] += 1
                    else:
                        self.counters["provisioning_failures"] += 1
                    self._event(t, w.fail_reason, w.pool, w.wid)
                else:
                    w.state = WARMING
                    w.timer_end = t + float(self.lc["warming_s"])
                    self._event(t, "worker_warming", w.pool, w.wid)
            elif w.state == WARMING and w.timer_end <= t:
                w.state = ACTIVE
                w.t_active = t
                w.last_hb = t
                self._event(t, "worker_active", w.pool, w.wid, ready_delay_s=round(t - w.t_requested, 3),
                            restart=w.is_restart)
            elif w.state == DRAINING and not w.inflight:
                w.state = TERMINATED
                w.t_end = t
                self._event(t, "worker_terminated", w.pool, w.wid)
            if w.state in (ACTIVE, DRAINING) and w.stalled_until <= t and t - w.last_hb >= self.hb_interval:
                w.last_hb = t

    def spawn(self, pool: int, t: float) -> bool:
        nonterminal = [w for w in self.workers if w.pool == pool and w.state not in (FAILED, TERMINATED)]
        if t - self.last_spawn[pool] < float(self.lc["spawn_cooldown_s"]):
            self.counters["spawns_blocked"] += 1
            return False
        if len(nonterminal) >= int(self.lc["max_workers_per_pool"]):
            self.counters["spawns_blocked"] += 1
            return False
        k = self.spawn_count[pool]
        self.spawn_count[pool] += 1
        n = len(self.trace.provisioning_delay_s[POOLS[pool]])
        delay = float(self.trace.provisioning_delay_s[POOLS[pool]][k % n])
        fails = bool(self.trace.provisioning_fails[POOLS[pool]][k % n])
        timeout = float(self.lc["provisioning_timeout_s"])
        w = self._new_worker(pool, t)
        if delay > timeout:
            w.fail_provisioning = True
            w.fail_reason = "provisioning_timeout"
            w.timer_end = t + timeout
        else:
            w.fail_provisioning = fails
            w.fail_reason = "provisioning_failed" if fails else ""
            w.timer_end = t + delay
        self.last_spawn[pool] = t
        self.counters["spawns"] += 1
        self._tick_spawn_cost[pool] += float(self.cfg["cost"]["spawn_cost"])
        self._event(t, "spawn", pool, w.wid, provisioning_delay_s=round(delay, 3))
        return True

    def terminate(self, pool: int, t: float) -> bool:
        ws = self.alive_active(pool)
        if len(ws) <= int(self.lc["min_workers_per_pool"]) or not ws:
            return False
        w = min(ws, key=lambda x: (len(x.inflight), -x.order))
        w.state = DRAINING
        self.counters["terminations"] += 1
        self._event(t, "terminate", pool, w.wid)
        return True

    def apply_capacity_actions(self, actions: list[int], t: float) -> None:
        for pool, act in enumerate(actions):
            if act == ACT_SPAWN:
                for _ in range(int(self.lc.get("max_spawns_per_decision", 1))):
                    if not self.spawn(pool, t):
                        break
            elif act == ACT_TERMINATE:
                self.terminate(pool, t)

    # ------------------------------------------------------------------ main loop
    def _route(self, r: int) -> None:
        a = float(self.arrival[r])
        for p in range(len(POOLS)):
            self._advance(p, a)
        elig = self.eligible_pools(a)
        if elig:
            pool = int(self.router.choose(self, r, a))
            if pool not in elig:
                pool = int(elig[int(self.policy_rng.integers(len(elig)))])
                self.counters["router_fallbacks"] += 1
        else:
            pool = 0  # gateway behaviour with no healthy workers: route to the CPU queue
            self.counters["router_fallbacks"] += 1
        self.req_pool[r] = pool
        if len(self.queues[pool]) >= self.max_queue:
            self.status[r] = ST_REJECTED
            self.finish[r] = a
            return
        self.queues[pool].append(r)

    def step_tick(self, t: int, capacity_actions: list[int] | None = None) -> None:
        tf = float(t)
        self._apply_failures(tf)
        self._lifecycle(tf)
        if t < self.duration and t % self.decision_interval == 0:
            actions = capacity_actions if capacity_actions is not None else self.scaler.decide(self, tf)
            self.apply_capacity_actions(list(actions), tf)
        n_arr = 0
        while self._next_req < self.trace.n_requests and self.arrival[self._next_req] < t + 1:
            self._route(self._next_req)
            self._next_req += 1
            n_arr += 1
        for p in range(len(POOLS)):
            self._advance(p, t + 1.0)
            self._expire_queue(p, t + 1.0)
        busy_s, completed, succeeded = self._finalize(tf, t + 1.0)
        self._account(tf, n_arr, busy_s, completed, succeeded)

    def _account(self, t: float, n_arr: int, busy_s: float, completed: int, succeeded: int) -> None:
        """Record the 1 Hz time series and bill the tick [t, t+1)."""
        prov_frac = float(self.cfg["cost"]["provisioning_cost_fraction"])
        c_spawn = sum(self._tick_spawn_cost)
        by_pool = list(self._tick_spawn_cost)
        self._tick_spawn_cost = [0.0, 0.0, 0.0]
        c_prov = c_busy = c_idle = c_drain = 0.0
        active_slots = prov_slots = active_workers = pending = 0
        aw_pool = [0, 0, 0]
        as_pool = [0, 0, 0]
        busy_pool = [0.0, 0.0, 0.0]
        mem = []
        for w in self.workers:
            c = float(self.pcfg[w.pool]["cost_per_s"])
            if w.state in (PROVISIONING, WARMING):
                pending += 1
                prov_slots += w.slots
                c_prov += c * prov_frac
                by_pool[w.pool] += c * prov_frac
            elif w.state == ACTIVE:
                active_workers += 1
                active_slots += w.slots
                aw_pool[w.pool] += 1
                as_pool[w.pool] += w.slots
                busy_pool[w.pool] += w.tick_busy
                mem.append(w.cache_mb / w.memory_mb)
                frac = min(1.0, w.tick_busy / w.slots)
                c_busy += c * frac
                c_idle += c * (1.0 - frac)
                by_pool[w.pool] += c
            elif w.state == DRAINING:
                c_drain += c
                by_pool[w.pool] += c
        for k, v in (("spawn", c_spawn), ("provisioning", c_prov), ("active_busy", c_busy),
                     ("active_idle", c_idle), ("draining", c_drain)):
            self.cost[k] += v
        for i, p in enumerate(POOLS):
            self.cost_by_pool[p] += by_pool[i]
        ts = self._ts
        ql = [len(q) for q in self.queues]
        row = {
            "t": t, "arrivals": n_arr, "queue_total": sum(ql), "queue_cpu": ql[0], "queue_gpu": ql[1],
            "queue_quantized": ql[2], "busy_slots": busy_s, "active_slots": active_slots,
            "provisioning_slots": prov_slots, "active_workers": active_workers, "pending_workers": pending,
            "cost": c_spawn + c_prov + c_busy + c_idle + c_drain, "cost_spawn": c_spawn,
            "cost_provisioning": c_prov, "cost_active_busy": c_busy, "cost_active_idle": c_idle,
            "cost_draining": c_drain, "cost_cpu": by_pool[0], "cost_gpu": by_pool[1],
            "cost_quantized": by_pool[2], "memory_util": float(np.mean(mem)) if mem else 0.0,
            "eligible_pools": len(self.eligible_pools(t)), "completed": completed, "succeeded": succeeded,
            "evictions": self._tick_evictions,
        }
        self._tick_evictions = 0
        for i, p in enumerate(POOLS):
            row[f"active_workers_{p}"] = aw_pool[i]
            row[f"active_slots_{p}"] = as_pool[i]
            row[f"busy_{p}"] = busy_pool[i]
        for k, v in row.items():
            ts[k].append(float(v))

    def run(self) -> SimResult:
        for t in range(self.horizon):
            self.step_tick(t)
        return self.result()

    def result(self) -> SimResult:
        status = self.status.copy()
        status[status == ST_PENDING] = ST_UNFINISHED
        workers = [
            {
                "id": w.wid, "pool": POOLS[w.pool], "state": w.state, "requested_s": w.t_requested,
                "active_s": w.t_active, "end_s": w.t_end, "restart": w.is_restart, "fail_reason": w.fail_reason,
            }
            for w in self.workers
        ]
        return SimResult(
            scenario_name=self.cfg["name"],
            duration_s=float(self.duration),
            warmup_s=self.warmup,
            horizon_s=float(self.horizon),
            arrival_s=self.arrival,
            model_idx=self.req_model,
            status=status,
            pool=self.req_pool,
            start_s=self.start,
            finish_s=self.finish,
            cold=self.cold,
            timeseries={k: np.asarray(v, dtype=float) for k, v in self._ts.items()},
            events=self.events,
            workers=workers,
            counters=dict(self.counters),
            cost=dict(self.cost),
            cost_by_pool=dict(self.cost_by_pool),
            pool_slots={p: int(self.pcfg[i]["slots"]) for i, p in enumerate(POOLS)},
        )
