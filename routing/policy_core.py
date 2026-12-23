"""Pure routing / scaling decision rules shared by the live gateway and the simulator.

Everything here is free of I/O so that the same rule is exercised by the FastAPI routers
(``routing/baselines.py``), by the simulator policy adapters (``rl/policies.py``) and by the
unit tests. Pools are always ordered cpu, gpu, quantized.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

POOL_NAMES: tuple[str, ...] = ("cpu", "gpu", "quantized")
POOL_QUEUES: tuple[str, ...] = tuple(f"queue_{p}" for p in POOL_NAMES)
MODEL_NAMES: tuple[str, ...] = ("model_tiny", "model_medium", "model_large", "default")

ROUTING_OBS_DIM = 14
CAPACITY_OBS_DIM = 15


@dataclass(frozen=True)
class PoolSnapshot:
    """What a router can observe about one eligible pool."""

    index: int  # position in POOL_NAMES
    queue_depth: int  # requests waiting (not yet started)
    busy: int = 0  # occupied concurrency slots
    slots: int = 0  # total concurrency slots of healthy workers
    warm: bool = False  # requested model is loaded on at least one healthy worker

    @property
    def utilization(self) -> float:
        return self.busy / self.slots if self.slots > 0 else 1.0

    @property
    def outstanding_ratio(self) -> float:
        """(queued + in service) per slot; > 1 means requests are waiting."""
        return (self.queue_depth + self.busy) / self.slots if self.slots > 0 else float("inf")


def least_loaded_choice(pools: list[PoolSnapshot]) -> int:
    """Shallowest queue; ties broken by lower slot utilization, then pool order."""
    if not pools:
        raise ValueError("no eligible pools")
    return min(pools, key=lambda p: (p.queue_depth, p.utilization, p.index)).index


def round_robin_choice(pools: list[PoolSnapshot], counter: int) -> int:
    if not pools:
        raise ValueError("no eligible pools")
    ordered = sorted(pools, key=lambda p: p.index)
    return ordered[counter % len(ordered)].index


def cache_aware_choice(pools: list[PoolSnapshot], spill_ratio: float = 1.0) -> int:
    """Prefer a pool where the model is warm unless that pool is saturated.

    Among warm pools whose outstanding work per slot is below ``spill_ratio`` choose the least
    loaded one; if none qualifies, fall back to the least-outstanding pool overall.
    """
    if not pools:
        raise ValueError("no eligible pools")
    warm = [p for p in pools if p.warm and p.outstanding_ratio < spill_ratio]
    candidates = warm if warm else pools
    return min(candidates, key=lambda p: (p.outstanding_ratio, p.queue_depth, p.index)).index


def routing_observation(
    complexity: float,
    model: int,
    queue_depths: Sequence[float],
    loads: Sequence[float],
    warm: Sequence[bool],
) -> np.ndarray:
    """14-dim observation layout of rl/environment.py (routing-v1) and rl/feature_extractor.py."""
    one_hot = [0.0, 0.0, 0.0, 0.0]
    one_hot[model] = 1.0
    q = [min(1.0, d / 1000.0) for d in queue_depths]
    w = [min(1.0, max(0.0, x)) for x in loads]
    c = [1.0 if x else 0.0 for x in warm]
    return np.array([complexity] + one_hot + q + w + c, dtype=np.float32)


def capacity_observation(active: Sequence[int], pending: Sequence[int], queue: Sequence[int]) -> np.ndarray:
    """15-dim observation layout of rl/capacity_environment.py (capacity-v1).

    Per pool: [active/10, queue/(active*50), has_active, pending/10, queue/1000].
    This intentionally reproduces the training environment's definitions (utilization as
    backlog per 50 requests of active capacity, and the has-active flag in the "cache" slot).
    """
    obs: list[float] = []
    for a, p, q in zip(active, pending, queue, strict=True):
        obs.extend([
            min(1.0, a / 10.0),
            min(1.0, q / max(1, a * 50.0)),
            1.0 if a > 0 else 0.0,
            min(1.0, p / 10.0),
            min(1.0, q / 1000.0),
        ])
    return np.array(obs, dtype=np.float32)


@dataclass
class ThresholdScalerConfig:
    """Reactive threshold autoscaler (HPA-style) parameters."""

    scale_up_utilization: float = 0.8
    scale_down_utilization: float = 0.3
    up_window_s: int = 10
    down_window_s: int = 60
    min_workers: int = 1


def threshold_decision(
    utilization: float,
    active: int,
    pending: int,
    above_for_s: int,
    below_for_s: int,
    queue: int,
    cfg: ThresholdScalerConfig,
) -> int:
    """Per-pool decision (0 terminate, 1 no-op, 2 spawn), same encoding as the capacity env.

    * spawn when the pool has queued work and no capacity at all, or when utilization has
      stayed above the scale-up threshold for ``up_window_s`` and nothing is already pending;
    * terminate when utilization has stayed below the scale-down threshold for
      ``down_window_s`` and more than ``min_workers`` workers are active.
    """
    if active + pending < cfg.min_workers:
        return 2
    if active == 0 and pending == 0 and queue > 0:
        return 2
    if above_for_s >= cfg.up_window_s and pending == 0:
        return 2
    if below_for_s >= cfg.down_window_s and active > cfg.min_workers and pending == 0:
        return 0
    return 1
