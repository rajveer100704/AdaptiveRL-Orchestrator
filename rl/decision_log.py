"""Bounded, structured per-decision logging for routing policies in ``cluster-sim-v1``.

``RoutingDecisionRecorder`` wraps any router. It calls the wrapped router exactly once per
decision, draws nothing from any random generator and does not mutate the simulator, so an
episode produces bit-identical results with or without it (asserted by tests). It is not part of
the fingerprinted simulator code, so adding it does not change any experiment cache key.

Fallback semantics being measured (``ClusterSimulator._route``):

* the router is called only when at least one pool is eligible (``eligible_pools(now)``: a
  visible worker with a fresh heartbeat). If the chosen pool is not eligible, the request is sent
  to a uniformly random eligible pool and ``router_fallbacks`` is incremented;
* if no pool is eligible, the router is **not** called, the request goes to the CPU queue and
  ``router_fallbacks`` is incremented.

The recorder sees the first kind directly. The second kind never reaches a router, so it is
derived as ``router_fallbacks - ineligible_choices`` in ``finalize``.

Reward components use the training definition of ``rl.sim_env.ClusterRoutingEnv`` with the
*realised* latency of the request (the environment uses a predicted latency at routing time,
which equals the realised one for most requests without failures). They are diagnostics, not the
training signal.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from rl.cluster_sim import (
    ACTIVE,
    DRAINING,
    FAILED,
    POOLS,
    PROVISIONING,
    ST_REJECTED,
    ST_SUCCESS,
    TERMINATED,
    WARMING,
    ClusterSimulator,
)

STATUS_NAMES = {0: "pending", 1: "success", 2: "failed_error", 3: "failed_crash", 4: "timeout_queue",
                5: "timeout_late", 6: "rejected", 7: "unfinished"}

# defaults of rl.sim_env.ClusterRoutingEnv
LOST_PENALTY = 6.0
QUALITY_WEIGHT = 2.0
FALLBACK_PENALTY = 0.5


def _softmax(x: np.ndarray) -> np.ndarray:
    z = np.exp(x - np.max(x))
    return z / z.sum()


def policy_observation(router: Any, sim: ClusterSimulator, req: int, now: float) -> np.ndarray | None:
    """The exact observation a PPO router acts on, or None for heuristic routers."""
    from rl.masked_router import MaskedPPORouter
    from rl.policies import PPORouter, routing_obs_from_sim
    from rl.sim_env import PPORouterV2, routing_obs_v2

    if isinstance(router, MaskedPPORouter):
        return router.observation(sim, req, now)
    if isinstance(router, PPORouterV2):
        return routing_obs_v2(sim, req, now)
    if isinstance(router, PPORouter):
        return routing_obs_from_sim(sim, req, now)
    return None


def pool_worker_states(sim: ClusterSimulator, pool: int, now: float) -> dict[str, int]:
    """Worker counts in ``pool`` by lifecycle state, splitting FAILED and ACTIVE by heartbeat freshness."""
    c: Counter[str] = Counter()
    for w in sim.workers:
        if w.pool != pool or w.state == TERMINATED:
            continue
        if w.state in (ACTIVE, FAILED):
            fresh = sim.healthy(w, now)
            if w.state == ACTIVE:
                c["active_fresh_hb" if fresh else "active_stale_hb"] += 1
            else:
                c["failed_undetected" if fresh else "failed_detected"] += 1
        elif w.state in (PROVISIONING, WARMING):
            c["pending"] += 1
        elif w.state == DRAINING:
            c["draining"] += 1
    return dict(c)


def ineligibility_reason(states: dict[str, int]) -> str:
    """Why a pool has no visible worker with a fresh heartbeat, from ``pool_worker_states``."""
    if not states:
        return "no_workers"
    if states.get("active_stale_hb"):
        return "active_heartbeat_stale"  # stalled workers
    if states.get("failed_detected") and not states.get("pending"):
        return "crashed_detected"
    if states.get("failed_detected") and states.get("pending"):
        return "crashed_detected_replacement_pending"
    if states.get("pending") and not states.get("draining"):
        return "only_provisioning_or_warming"
    if states.get("draining") and not states.get("pending"):
        return "only_draining"
    return "other:" + ",".join(f"{k}={v}" for k, v in sorted(states.items()))


class RoutingDecisionRecorder:
    """Wraps a router and records each decision; keeps at most ``max_records`` full records but
    always aggregates every decision."""

    def __init__(self, router: Any, max_records: int = 5000, record_from: float = 0.0):
        self.router = router
        self.name = getattr(router, "name", type(router).__name__)
        self.max_records = int(max_records)
        self.record_from = float(record_from)
        self.records: list[dict[str, Any]] = []
        self.n_decisions = 0
        self.n_ineligible_choices = 0
        self.dropped = 0
        self._pending: dict[int, dict[str, Any]] = {}

    # router protocol -------------------------------------------------------------------------
    def reset(self, rng: np.random.Generator) -> None:
        self.router.reset(rng)

    def choose(self, sim: ClusterSimulator, req: int, now: float) -> int:
        obs = policy_observation(self.router, sim, req, now)
        elig = sim.eligible_pools(now)  # pure: same call _route made just before calling us
        chosen = int(self.router.choose(sim, req, now))
        self.n_decisions += 1
        ok = chosen in elig
        if not ok:
            self.n_ineligible_choices += 1
        if now < self.record_from:
            return chosen
        if len(self.records) >= self.max_records:
            self.dropped += 1
            return chosen
        pools: list[dict[str, Any]] = []
        for p in range(len(POOLS)):
            busy, slots = sim.pool_load(p, now)
            pools.append({"pool": POOLS[p], "eligible": p in elig, "queue": sim.queue_len(p),
                          "busy_slots": busy, "slots": slots, "workers": pool_worker_states(sim, p, now)})
        rec: dict[str, Any] = {
            "req": int(req), "t": round(float(now), 4), "model": int(sim.req_model[req]),
            "complexity": round(float(sim.req_cx[req]), 4), "chosen": POOLS[chosen],
            "chosen_eligible": ok, "eligible": [POOLS[p] for p in elig], "pools": pools,
        }
        if not ok:
            rec["ineligibility_reason"] = ineligibility_reason(pools[chosen]["workers"])
        if obs is not None:
            policy = self.router.policy
            logits = policy.logits(obs)
            probs = _softmax(np.asarray(logits, dtype=np.float64))
            rec["action_probs"] = {POOLS[i]: round(float(v), 6) for i, v in enumerate(probs)}
            rec["obs"] = [round(float(v), 5) for v in obs]
        last = getattr(self.router, "last_decision", None)
        if last is not None:  # masked router: what the unmasked policy would have chosen
            rec["unmasked_choice"] = POOLS[last["unmasked_action"]]
            rec["masked"] = bool(last["masked"])
        self.records.append(rec)
        return chosen

    # after the episode -----------------------------------------------------------------------
    def finalize(self, sim: ClusterSimulator) -> dict[str, Any]:
        """Fill effective destination, outcome and reward components; return aggregate summary."""
        lat_by: dict[str, list[float]] = {}
        transitions: Counter[str] = Counter()
        reasons: Counter[str] = Counter()
        for rec in self.records:
            r = rec["req"]
            eff = int(sim.req_pool[r])
            st = int(sim.status[r])
            rec["effective"] = POOLS[eff] if eff >= 0 else None
            rec["fallback"] = rec["effective"] != rec["chosen"]
            rec["status"] = STATUS_NAMES.get(st, str(st))
            fin = float(sim.finish[r])
            lat = fin - float(sim.arrival[r]) if np.isfinite(fin) else float("inf")
            rec["latency_s"] = round(lat, 4) if np.isfinite(lat) else None
            lost = st != ST_SUCCESS or st == ST_REJECTED or not np.isfinite(lat) or lat > sim.timeout
            q = float(sim.pcfg[eff].get("quality_degradation", 0.0)) if eff >= 0 else 0.0
            comp = {"latency": 0.0 if lost else -lat, "lost": -LOST_PENALTY if lost else 0.0,
                    "quality": 0.0 if lost else -QUALITY_WEIGHT * q,
                    "fallback": -FALLBACK_PENALTY if rec["fallback"] else 0.0}
            comp["total"] = sum(comp.values())
            rec["reward_components"] = {k: round(v, 4) for k, v in comp.items()}
            transitions[f'{rec["chosen"]}->{rec["effective"]}'] += 1
            if not rec["chosen_eligible"]:
                reasons[rec["ineligibility_reason"]] += 1
            if np.isfinite(lat) and not lost:
                lat_by.setdefault(rec["effective"], []).append(lat)
        total_fb = int(sim.counters["router_fallbacks"])
        return {
            "router": self.name,
            "decisions": self.n_decisions,
            "records": len(self.records),
            "records_dropped": self.dropped,
            "router_fallbacks_counter": total_fb,
            "fallbacks_policy_chose_ineligible": self.n_ineligible_choices,
            "fallbacks_no_eligible_pool": total_fb - self.n_ineligible_choices,
            "recorded_ineligibility_reasons": dict(reasons),
            "recorded_masked_decisions": sum(1 for r in self.records if r.get("masked")),
            "recorded_chosen_to_effective": dict(transitions),
            "recorded_success_latency_mean_by_effective_pool": {k: round(float(np.mean(v)), 4)
                                                                for k, v in lat_by.items()},
        }
