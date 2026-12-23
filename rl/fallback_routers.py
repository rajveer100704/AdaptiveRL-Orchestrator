"""Eligible-pool fallback routers R0-R3 of the fallback-ranking follow-up.

Registration: ``docs/fallback_ranking_followup_registration.yaml`` (section ``routers``).
Additive: no simulator, policy or existing router file changes. Every router wraps a frozen v2
routing checkpoint (20-dim observation, Discrete(3)) and differs only in what happens when the
policy's original pick is not eligible (``ClusterSimulator.eligible_pools(now)``):

========  ============  ===============================================================
arm       router name   ineligible original pick
========  ============  ===============================================================
R0        ``ppo_r0``    returned unchanged; the simulator's ``_route`` then draws a uniform
                        random eligible pool from ``policy_rng`` (bit-identical to the
                        existing ``ppo`` / ``PPORouterV2`` strategy)
R1        ``ppo_rank``  ``argmax(where(eligible_mask, logits, -inf))`` (ties -> lowest index)
R2        ``ppo_ll``    ``least_loaded_choice`` over the eligible pools (the snapshots the
                        existing ``LeastLoadedRouter`` uses)
R3        ``ppo_fixed`` first eligible pool in the fixed priority order [gpu, quantized, cpu]
========  ============  ===============================================================

Rules shared by all four: the observation and the logits are computed once per decision; the
original pick is ``int(np.argmax(logits))`` (exactly ``NumpyMlpPolicy.act`` for Discrete(3)); an
eligible original pick is always returned unchanged; R1-R3 consume no random numbers; routing never
uses softmax probabilities (``argmax(softmax(logits))`` is computed for logging only, to count
``n_rank_discrepancy``). An empty eligible set never reaches a router inside the simulator (the
request goes to the CPU queue); called directly in that state the router returns 0 (CPU).

Per decision the router appends compact columns (request index, original pick, returned pick,
3-bit eligibility mask, softmax argmax) and keeps the float64 logits only for unusual decisions
(original pick ineligible, or softmax argmax != logit argmax), or for every decision when built
with ``full_dump=True``. ``episode_log`` turns them into the per-episode counters, the
decision-stream sha256 and the sidecar arrays.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from rl.cluster_sim import ClusterSimulator, SimResult
from rl.policies import _snapshots
from rl.scenarios import POOLS
from routing.policy_core import least_loaded_choice

RULE_ROUTER_NAMES = {"simulator": "ppo_r0", "rank": "ppo_rank", "least_loaded": "ppo_ll", "fixed": "ppo_fixed"}
ROUTER_RULES = {v: k for k, v in RULE_ROUTER_NAMES.items()}
FALLBACK_ROUTERS = tuple(RULE_ROUTER_NAMES.values())
ARM_OF_ROUTER = {"ppo_r0": "R0", "ppo_rank": "R1", "ppo_ll": "R2", "ppo_fixed": "R3"}

R3_PRIORITY = ("gpu", "quantized", "cpu")  # registration D1; never revised from results
R3_PRIORITY_INDEX = tuple(POOLS.index(p) for p in R3_PRIORITY)
EMPTY_ELIGIBLE_POOL = 0  # CPU, as ClusterSimulator._route with no eligible pool

# canonical byte encoding of one routing decision for the decision-stream sha256 (7 bytes per row)
DECISION_DTYPE = np.dtype([("req", "<i4"), ("original", "i1"), ("final", "i1"), ("mask", "i1")])


def stable_softmax(z: np.ndarray) -> np.ndarray:
    """Log-sum-exp stable softmax (logging only; never used for a routing decision)."""
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - np.max(z))
    return e / e.sum()


def eligible_mask_bits(eligible: list[int] | tuple[int, ...]) -> int:
    bits = 0
    for p in eligible:
        bits |= 1 << int(p)
    return bits


def decision_stream_sha256(req: np.ndarray, original: np.ndarray, final: np.ndarray, mask: np.ndarray) -> str:
    rows = np.empty(len(req), dtype=DECISION_DTYPE)
    rows["req"] = req
    rows["original"] = original
    rows["final"] = final
    rows["mask"] = mask
    return hashlib.sha256(rows.tobytes()).hexdigest()


class FallbackPPORouter:
    """Frozen v2 routing policy with a registered eligible-pool fallback rule (R0-R3)."""

    def __init__(self, policy: Any, rule: str, full_dump: bool = False):
        from rl.sim_env import ROUTING_OBS_V2_DIM

        if rule not in RULE_ROUTER_NAMES:
            raise ValueError(f"unknown fallback rule {rule!r}; expected one of {sorted(RULE_ROUTER_NAMES)}")
        if policy.action_nvec != [3] or policy.obs_dim != ROUTING_OBS_V2_DIM:
            raise ValueError("fallback routers need a v2 routing checkpoint (20-dim observations, Discrete(3))")
        self.policy = policy
        self.rule = rule
        self.name = RULE_ROUTER_NAMES[rule]
        self.full_dump = bool(full_dump)
        self._clear()

    def _clear(self) -> None:
        self._req: list[int] = []
        self._orig: list[int] = []
        self._chosen: list[int] = []
        self._mask: list[int] = []
        self._smax: list[int] = []
        self._logit_req: list[int] = []
        self._logits: list[np.ndarray] = []

    def reset(self, rng: np.random.Generator) -> None:
        # R0 keeps the simulator's own fallback stream; R1-R3 draw nothing. The generator is unused.
        self._clear()

    def choose(self, sim: ClusterSimulator, req: int, now: float) -> int:
        from rl.sim_env import routing_obs_v2

        obs = routing_obs_v2(sim, req, now)
        logits = np.asarray(self.policy.logits(obs), dtype=np.float64)
        original = int(np.argmax(logits))  # == NumpyMlpPolicy.act(obs)[0] for Discrete(3)
        elig = sim.eligible_pools(now)  # pure; the same call _route made just before calling us
        if original in elig or self.rule == "simulator":
            final = original
        elif not elig:
            final = EMPTY_ELIGIBLE_POOL
        elif self.rule == "rank":
            mask = np.zeros(len(logits), dtype=bool)
            mask[elig] = True
            final = int(np.argmax(np.where(mask, logits, -np.inf)))
        elif self.rule == "least_loaded":
            final = int(least_loaded_choice(_snapshots(sim, req, now)))
        else:  # fixed priority
            final = next(p for p in R3_PRIORITY_INDEX if p in elig)
        smax = int(np.argmax(stable_softmax(logits)))
        self._req.append(int(req))
        self._orig.append(original)
        self._chosen.append(final)
        self._mask.append(eligible_mask_bits(elig))
        self._smax.append(smax)
        if self.full_dump or original not in elig or smax != original:
            self._logit_req.append(int(req))
            self._logits.append(logits.copy())
        return final

    # after the episode -----------------------------------------------------------------------
    def episode_log(self, res: SimResult) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Per-episode counters (JSON-safe) and sidecar arrays; checks the fallback accounting."""
        req = np.asarray(self._req, dtype=np.int32)
        orig = np.asarray(self._orig, dtype=np.int8)
        chosen = np.asarray(self._chosen, dtype=np.int8)
        mask = np.asarray(self._mask, dtype=np.int8)
        smax = np.asarray(self._smax, dtype=np.int8)
        final_pool = np.asarray(res.pool, dtype=np.int8)
        final = final_pool[req] if len(req) else np.zeros(0, dtype=np.int8)
        orig_eligible = ((mask.astype(np.int16) >> orig.astype(np.int16)) & 1).astype(bool)
        n_decisions = int(len(req))
        n_orig_inelig = int(np.count_nonzero(~orig_eligible))
        override = final != orig
        n_override = int(np.count_nonzero(override))
        if np.any(final[orig_eligible] != orig[orig_eligible]):
            raise AssertionError("an eligible original pick was not routed unchanged")
        if n_override != n_orig_inelig:
            raise AssertionError(f"overrides {n_override} != ineligible original picks {n_orig_inelig}")
        if self.rule == "simulator":
            n_random = n_orig_inelig  # each ineligible pick is replaced by the simulator's uniform draw
        else:
            n_random = 0
            if not np.array_equal(final, chosen):
                raise AssertionError("the simulator overrode a deterministic fallback router")
        n_routed = int(np.count_nonzero(final_pool >= 0))
        fallback_empty = n_routed - n_decisions  # requests routed without calling the router
        fallback_ineligible = n_random
        router_fallbacks = int(res.counters["router_fallbacks"])
        if fallback_ineligible + fallback_empty != router_fallbacks:
            raise AssertionError(f"fallback split {fallback_ineligible} + {fallback_empty} != router_fallbacks "
                                 f"{router_fallbacks}")
        popcount = np.array([bin(int(m) & 7).count("1") for m in mask], dtype=np.int8)
        if fallback_empty > 0:
            min_elig: int | None = 0
        elif n_decisions:
            min_elig = int(popcount.min())
        else:
            min_elig = None
        shares = {}
        if n_override:
            cnt = np.bincount(final[override].astype(np.int64), minlength=len(POOLS))
            shares = {POOLS[i]: float(cnt[i] / n_override) for i in range(len(POOLS))}
        log: dict[str, Any] = {
            "router": self.name,
            "arm": ARM_OF_ROUTER[self.name],
            "rule": self.rule,
            "n_decisions": n_decisions,
            "n_requests_routed": n_routed,
            "n_orig_ineligible": n_orig_inelig,
            "n_override": n_override,
            "n_random_fallback": n_random,
            "n_empty_eligible": fallback_empty,
            "n_rank_discrepancy": int(np.count_nonzero(smax != orig)),
            "fallback_ineligible": fallback_ineligible,
            "fallback_empty": fallback_empty,
            "router_fallbacks": router_fallbacks,
            "min_eligible_pool_count": min_elig,
            "final_pool_shares_among_overrides": shares,
            "decision_sha256": decision_stream_sha256(req, orig, final, mask),
            "full_dump": self.full_dump,
            "n_logit_rows": len(self._logit_req),
        }
        lreq = np.asarray(self._logit_req, dtype=np.int32)
        logits = (np.vstack(self._logits).astype(np.float64) if self._logits
                  else np.zeros((0, len(POOLS)), dtype=np.float64))
        # R0 fallback draw index: position of the drawn pool in the sorted eligible list
        pos = np.searchsorted(req, lreq) if len(lreq) else np.zeros(0, dtype=np.int64)
        draw = np.full(len(lreq), -1, dtype=np.int8)
        if self.rule == "simulator":
            for i, j in enumerate(pos):
                m, o, f = int(mask[j]), int(orig[j]), int(final[j])
                if not (m >> o) & 1:
                    elig = [p for p in range(len(POOLS)) if (m >> p) & 1]
                    draw[i] = elig.index(f)
        arrays: dict[str, np.ndarray] = {
            "decision_req": req,
            "decision_original": orig,
            "decision_mask": mask,
            "decision_argmax_softmax": smax,
            "logit_req": lreq,
            "logit_logits": logits,
            "logit_time_s": np.asarray(res.arrival_s, dtype=np.float64)[lreq] if len(lreq) else np.zeros(0),
            "logit_final": final[pos] if len(lreq) else np.zeros(0, dtype=np.int8),
            "logit_fallback_draw_index": draw,
        }
        return log, arrays
