from shared.schemas import InferenceRequest, RoutingDecision
from broker.redis_manager import redis_manager
from shared.config import settings
from shared.logging import setup_logging
from datetime import datetime, timezone

logger = setup_logging()

HEALTHY_STATUSES = {"active", "healthy"}
POOL_QUEUE_BY_TOKEN = {"cpu": "queue_cpu", "gpu": "queue_gpu", "quantized": "queue_quantized",
                       "small": "queue_small", "large": "queue_large"}


def queue_for_worker(worker_id: str):
    """Map a worker id to its queue.

    Pool-manager workers are named ``worker-<pool>-<suffix>`` (cpu, gpu, quantized); the
    standalone workers of the original compose file used ``worker-small`` / ``worker-large``.
    """
    parts = worker_id.split("-")
    for token in parts[1:2] + parts:
        if token in POOL_QUEUE_BY_TOKEN:
            return POOL_QUEUE_BY_TOKEN[token]
    return None


def healthy_queues_from_heartbeats(heartbeats: dict, now: datetime, timeout_s: float) -> set:
    """Queues that have at least one worker with a fresh heartbeat that is not draining.

    Accepts both status spellings in use ("active" from workers/worker.py, "healthy" from
    workers/worker_pool_manager.py); previously only "active" and small/large ids were
    recognised, so pool-manager workers were never considered healthy.
    """
    healthy = set()
    for worker_id, hb in heartbeats.items():
        ts = hb.get("timestamp")
        if ts is None:
            continue
        hb_time = datetime.fromisoformat(ts.replace("Z", "+00:00")) if isinstance(ts, str) else ts
        if hb_time.tzinfo is None:
            hb_time = hb_time.replace(tzinfo=timezone.utc)
        age_s = (now - hb_time).total_seconds()
        if age_s >= timeout_s or hb.get("status") not in HEALTHY_STATUSES:
            continue
        if hb.get("state") in ("DRAINING", "TERMINATED", "PROVISIONING", "WARMING"):
            continue
        q = queue_for_worker(worker_id)
        if q:
            healthy.add(q)
    return healthy

class StaticRouter:
    def __init__(self):
        self.policy_version = "static_v1"

    async def get_healthy_queues(self):
        heartbeats = await redis_manager.get_worker_heartbeats()
        return healthy_queues_from_heartbeats(heartbeats, datetime.now(timezone.utc), settings.worker_heartbeat_timeout_s)

    async def route(self, request: InferenceRequest) -> RoutingDecision:
        healthy_queues = await self.get_healthy_queues()
        
        complexity = request.payload.get("complexity", 0.0)
        
        # Pools of the current deployment: heavy requests to the GPU pool, light ones to CPU.
        # (The original rule targeted queue_large / queue_small, which no worker consumes.)
        if complexity > 0.5:
            target = "queue_gpu"
            worker_prefix = "worker-gpu"
            reason = "High complexity"
        else:
            target = "queue_cpu"
            worker_prefix = "worker-cpu"
            reason = "Low complexity"
            
        if target not in healthy_queues:
            logger.warning("circuit_breaker_triggered", target_queue=target, healthy=list(healthy_queues))
            if healthy_queues:
                target = sorted(healthy_queues)[0]  # deterministic fallback
                worker_prefix = f"fallback-{target}"
                reason = "Fallback due to unhealthy original target"
            else:
                reason = "No healthy workers, routing blind"
                
        return RoutingDecision(
            selected_worker=worker_prefix,
            routing_reason=reason,
            queue_name=target,
            policy_version=self.policy_version
        )

static_router = StaticRouter()
