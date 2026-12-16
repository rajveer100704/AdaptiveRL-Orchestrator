import random

from routing.policy_core import POOL_QUEUES, PoolSnapshot, cache_aware_choice, least_loaded_choice
from shared.schemas import InferenceRequest, RoutingDecision
from shared.logging import setup_logging
from routing.static_router import static_router
from broker.redis_manager import redis_manager

logger = setup_logging()

class RoundRobinRouter:
    def __init__(self):
        self.policy_version = "round_robin_v1"
        self._index = 0
        
    async def route(self, request: InferenceRequest) -> RoutingDecision:
        healthy_queues = await static_router.get_healthy_queues()
        if not healthy_queues:
            target = "queue_small"
        else:
            sorted_queues = sorted(list(healthy_queues))
            target = sorted_queues[self._index % len(sorted_queues)]
            self._index += 1
            
        return RoutingDecision(
            selected_worker=f"worker-{target.split('_')[-1]}",
            routing_reason="Round Robin",
            queue_name=target,
            policy_version=self.policy_version
        )

class LeastLoadedRouter:
    def __init__(self):
        self.policy_version = "least_loaded_v1"
        
    async def route(self, request: InferenceRequest) -> RoutingDecision:
        healthy_queues = await static_router.get_healthy_queues()
        if not healthy_queues:
            return RoutingDecision(
                selected_worker="worker-small", 
                routing_reason="Fallback", 
                queue_name="queue_small", 
                policy_version=self.policy_version
            )
            
        depths = {}
        for q in healthy_queues:
            depths[q] = await redis_manager.get_queue_depth(q)

        # shared rule (routing/policy_core.py): shallowest backlog, deterministic tie-break
        ordered = sorted(depths)
        snaps = [PoolSnapshot(index=i, queue_depth=depths[q]) for i, q in enumerate(ordered)]
        target = ordered[least_loaded_choice(snaps)]
        
        return RoutingDecision(
            selected_worker=f"worker-{target.split('_')[-1]}",
            routing_reason=f"Least Loaded (depth: {depths[target]})",
            queue_name=target,
            policy_version=self.policy_version
        )

class RandomRouter:
    def __init__(self):
        self.policy_version = "random_v1"
        
    async def route(self, request: InferenceRequest) -> RoutingDecision:
        healthy_queues = await static_router.get_healthy_queues()
        if not healthy_queues:
            target = "queue_small"
        else:
            target = random.choice(list(healthy_queues))
            
        return RoutingDecision(
            selected_worker=f"worker-{target.split('_')[-1]}",
            routing_reason="Random",
            queue_name=target,
            policy_version=self.policy_version
        )

class CacheAwareRouter:
    """Prefer a healthy pool whose workers already have the requested model loaded.

    Uses the same rule as the simulator (routing/policy_core.cache_aware_choice): warm pools with
    spare capacity first, otherwise the pool with the least outstanding work per slot.
    """

    def __init__(self, spill_ratio: float = 1.0):
        self.policy_version = "cache_aware_v1"
        self.spill_ratio = spill_ratio

    async def route(self, request: InferenceRequest) -> RoutingDecision:
        healthy_queues = await static_router.get_healthy_queues()
        candidates = [q for q in POOL_QUEUES if q in healthy_queues]
        if not candidates:
            return RoutingDecision(selected_worker="fallback-worker", routing_reason="No healthy queues",
                                   queue_name="queue_cpu", policy_version=self.policy_version)
        heartbeats = await redis_manager.get_worker_heartbeats()
        model = request.model_name or "default"
        snaps = []
        for q in candidates:
            pool = q.split("_", 1)[1]
            hbs = [hb for wid, hb in heartbeats.items() if wid.startswith(f"worker-{pool}-")]
            busy = sum(int(hb.get("active_requests", 0)) for hb in hbs)
            slots = sum(int(hb.get("max_concurrency", 0)) for hb in hbs)
            warm = any(model in (hb.get("loaded_models") or []) for hb in hbs)
            depth = await redis_manager.get_queue_depth(q)
            snaps.append(PoolSnapshot(index=POOL_QUEUES.index(q), queue_depth=depth, busy=busy, slots=slots, warm=warm))
        target = POOL_QUEUES[cache_aware_choice(snaps, self.spill_ratio)]
        return RoutingDecision(
            selected_worker=f"worker-{target.split('_')[-1]}",
            routing_reason="Cache Aware",
            queue_name=target,
            policy_version=self.policy_version,
        )


round_robin_router = RoundRobinRouter()
cache_aware_router = CacheAwareRouter()
least_loaded_router = LeastLoadedRouter()
random_router = RandomRouter()
