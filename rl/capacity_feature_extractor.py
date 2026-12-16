"""Live observation for the PPO capacity autoscaler (scaling/autoscaler.py).

Uses the exact feature definitions of the environment the checkpoint was trained in
(rl/capacity_environment.py, via routing.policy_core.capacity_observation):
per pool ``[active/10, queue/(active*50), has_active, pending/10, queue/1000]``.

Previously the live extractor computed the second feature as heartbeat
``active_requests / max_concurrency``, a different quantity from the training environment's
backlog-per-capacity, so the deployed policy received inputs from another distribution
(training/serving skew, see docs/ppo_investigation.md).
"""

from typing import Any, Dict

import numpy as np

from routing.policy_core import capacity_observation


class CapacityFeatureExtractor:
    def __init__(self):
        self.pools = ["cpu", "gpu", "quantized"]

    def counts(self, registry: Dict[str, Any]) -> tuple[list[int], list[int]]:
        active = {p: 0 for p in self.pools}
        pending = {p: 0 for p in self.pools}
        for w_info in registry.values():
            pool = w_info.get("pool")
            if pool not in active:
                continue
            st = w_info.get("state")
            if st in ("PROVISIONING", "WARMING"):
                pending[pool] += 1
            elif st == "ACTIVE":
                active[pool] += 1
        return [active[p] for p in self.pools], [pending[p] for p in self.pools]

    def extract(self, queue_depths: Dict[str, int], registry: Dict[str, Any], heartbeats: Dict[str, Any]) -> np.ndarray:
        active, pending = self.counts(registry)
        queue = [int(queue_depths.get(f"queue_{p}", 0)) for p in self.pools]
        return capacity_observation(active, pending, queue).reshape(1, -1)


capacity_feature_extractor = CapacityFeatureExtractor()
