"""``ppo_masked``: a frozen PPO routing policy restricted to eligible pools at inference time.

Additive: no existing policy class, checkpoint format or simulator file changes. The wrapped
policy is unchanged; only the choice among its three actions is restricted to the pools the
simulator would accept (``ClusterSimulator.eligible_pools(now)``), so ``_route`` never has to
override it.

Semantics (``masked_choice``):

* the policy's probabilities are the softmax of its logits, computed once per decision;
* if the unmasked choice (argmax, or the stochastic sample) is eligible it is used unchanged;
* deterministic mode: the highest-probability eligible action (ties -> lowest pool index, as
  ``np.argmax``);
* stochastic mode: sample from the probabilities renormalised over eligible actions. One uniform
  draw per decision with two or more eligible actions; no draw when exactly one action is
  eligible (its probability is 1) and none in deterministic mode;
* empty eligible set: return ``EMPTY_ELIGIBLE_POOL`` (0 = CPU). This mirrors ``_route``, which
  in that case does not call the router at all and sends the request to the CPU queue; the
  wrapper is only asked in that state when called directly.

Randomness: the router uses only the generator the simulator passes to ``reset`` (derived from the
episode seed and drawn whether or not the router uses it), so stochastic sampling never touches the
simulator's own fallback stream and runs are reproducible per seed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rl.cluster_sim import ClusterSimulator

EMPTY_ELIGIBLE_POOL = 0  # CPU, as ClusterSimulator._route with no eligible pool


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - np.max(z))
    return e / e.sum()


def masked_choice(probs: np.ndarray, eligible: list[int] | tuple[int, ...] | set[int], deterministic: bool = True,
                  rng: np.random.Generator | None = None,
                  logits: np.ndarray | None = None) -> tuple[int, int, np.ndarray | None]:
    """Return (action, unmasked_action, masked_probs).

    ``masked_probs`` is the renormalised distribution over eligible actions (None when the eligible
    set is empty). In stochastic mode ``unmasked_action`` is the action the same uniform draw would
    have picked without the mask. When ``logits`` are given (as the router does), the eligible
    distribution is a softmax over the eligible logits only: mathematically p_j / S, but it cannot
    underflow to all zeros when the eligible actions are far less likely than an ineligible one.
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1 or len(p) == 0 or not np.all(np.isfinite(p)) or np.any(p < 0) or p.sum() <= 0:
        # softmax of finite logits never gets here; corrupt weights must fail loudly, not pick index 0
        raise ValueError(f"action probabilities must be finite, non-negative and not all zero: {p}")
    elig = sorted({int(i) for i in eligible if 0 <= int(i) < len(p)})
    if not elig:
        return EMPTY_ELIGIBLE_POOL, int(np.argmax(p)), None
    mask = np.zeros(len(p), dtype=bool)
    mask[elig] = True
    if logits is not None:
        z = np.asarray(logits, dtype=np.float64)
        if z.shape != p.shape or not np.all(np.isfinite(z)):
            raise ValueError("logits must be finite and match the probabilities")
        mp = np.zeros(len(p))
        mp[elig] = softmax(z[elig])
    else:
        mp = np.where(mask, p, 0.0)
        total = mp.sum()
        # probabilities only, and every eligible one underflowed to exactly 0 (logit gap > ~745):
        # uniform over eligible actions, ties -> lowest index in deterministic mode. The router
        # always passes logits, so it never takes this branch.
        mp = mp / total if total > 0 else mask / mask.sum()
    if deterministic:
        unmasked = int(np.argmax(p))
        action = unmasked if mask[unmasked] else int(np.argmax(mp))  # ties -> lowest pool index
        return action, unmasked, mp
    if rng is None:
        raise ValueError("stochastic masked_choice needs a numpy Generator")
    if len(elig) == 1:
        return elig[0], elig[0], mp  # probability 1: no draw
    u = float(rng.random())  # the only draw: u in [0, 1)
    cum = np.cumsum(p)
    x = u * cum[-1]  # strictly below cum[-1], so a zero-probability action is never sampled
    unmasked = int(np.searchsorted(cum, x, side="right"))
    if mask[unmasked]:
        # an eligible unmasked sample is kept unchanged
        return unmasked, unmasked, mp
    # The sample fell on an ineligible action i (p_i > 0 by construction). Reuse the position of u
    # inside i's interval, v uniform on [0, 1), to pick an eligible action in proportion to mp.
    # Marginal probability of eligible action j: p_j + (1 - S) * p_j / S = p_j / S = mp_j, where S
    # is the eligible mass: exactly the renormalised distribution, from a single uniform draw.
    lo = cum[unmasked - 1] if unmasked > 0 else 0.0
    v = min(max((x - lo) / p[unmasked], 0.0), np.nextafter(1.0, 0.0))
    pos = [j for j in elig if mp[j] > 0]  # all eligible actions when total == 0 (uniform mp)
    ecum = np.cumsum(mp[pos])
    k = int(np.searchsorted(ecum, v * ecum[-1], side="right"))
    action = int(pos[min(k, len(pos) - 1)])
    return action, unmasked, mp


class MaskedPPORouter:
    """Wraps a frozen routing ``NumpyMlpPolicy`` (observation v1 or v2) and masks ineligible pools."""

    name = "ppo_masked"

    def __init__(self, policy: Any, deterministic: bool = True):
        from rl.policies import ROUTING_OBS_DIM
        from rl.sim_env import ROUTING_OBS_V2_DIM

        if policy.action_nvec != [3] or policy.obs_dim not in (ROUTING_OBS_DIM, ROUTING_OBS_V2_DIM):
            raise ValueError("masked router needs a Discrete(3) routing checkpoint with 14- or 20-dim observations")
        self.policy = policy
        self.obs_version = "v2" if policy.obs_dim == ROUTING_OBS_V2_DIM else "v1"
        self.deterministic = bool(deterministic)
        self.rng: np.random.Generator | None = None
        self.n_decisions = 0
        self.n_masked = 0
        self.last_decision: dict[str, Any] | None = None

    def reset(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.n_decisions = 0
        self.n_masked = 0
        self.last_decision = None

    def observation(self, sim: ClusterSimulator, req: int, now: float) -> np.ndarray:
        """The exact observation the wrapped policy was trained on (a fresh array per call)."""
        if self.obs_version == "v2":
            from rl.sim_env import routing_obs_v2

            return routing_obs_v2(sim, req, now)
        from rl.policies import routing_obs_from_sim

        return routing_obs_from_sim(sim, req, now)

    def choose(self, sim: ClusterSimulator, req: int, now: float) -> int:
        obs = self.observation(sim, req, now)
        logits = np.asarray(self.policy.logits(obs), dtype=np.float64)
        probs = softmax(logits)
        elig = sim.eligible_pools(now)
        action, unmasked, mp = masked_choice(probs, elig, self.deterministic, self.rng, logits=logits)
        self.n_decisions += 1
        if action != unmasked:
            self.n_masked += 1
        self.last_decision = {"probs": probs, "masked_probs": mp, "eligible": list(elig),
                              "unmasked_action": unmasked, "action": action, "masked": action != unmasked}
        return action
