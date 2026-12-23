import json
from datetime import datetime
import time
from redis.asyncio import Redis
from redis.exceptions import ResponseError
from shared.config import settings
from typing import Dict, Any
from shared.logging import setup_logging

logger = setup_logging()

class RedisQueueManager:
    def __init__(self):
        self.redis = Redis.from_url(settings.redis_url, decode_responses=True)

    async def ensure_consumer_group(self, stream_name: str, group_name: str):
        try:
            await self.redis.xgroup_create(stream_name, group_name, id='0', mkstream=True)
            logger.info("consumer_group_created", group_name=group_name, stream_name=stream_name)
        except Exception as e:
            if 'BUSYGROUP' in str(e):
                pass
            else:
                logger.error("consumer_group_creation_failed", error=str(e))

    async def enqueue(self, stream_name: str, payload: Dict[str, Any]) -> str:
        from opentelemetry import propagate
        # Inject trace context into payload for async tracing
        propagate.inject(payload)
        payload_str = {k: json.dumps(v) if not isinstance(v, str) else v for k, v in payload.items()}
        message_id = await self.redis.xadd(stream_name, payload_str)
        return message_id

    async def consume(self, stream_name: str, group_name: str, consumer_name: str, count: int = 1, block: int = 2000):
        messages = await self.redis.xreadgroup(group_name, consumer_name, {stream_name: '>'}, count=count, block=block)
        results = []
        if messages:
            for _stream, msgs in messages:
                for message_id, msg_data in msgs:
                    parsed_data = {}
                    for k, v in msg_data.items():
                        try:
                            parsed_data[k] = json.loads(v)
                        except (ValueError, TypeError):
                            parsed_data[k] = v
                    results.append((message_id, parsed_data))
        return results

    async def acknowledge(self, stream_name: str, group_name: str, message_id: str):
        await self.redis.xack(stream_name, group_name, message_id)
        
    async def get_queue_depth(self, stream_name: str) -> int:
        """Backlog of a stream: entries not yet delivered (lag) + delivered but unacknowledged (pending).

        ``XLEN`` is NOT a backlog: acknowledged entries stay in the stream, so XLEN grows with
        every request ever enqueued. Using it made LeastLoaded compare lifetime totals and made the
        gateway's ``max_queue_depth`` backpressure reject every request after 1000 total.
        Falls back to XLEN only when the server cannot report consumer-group lag (Redis < 7).
        """
        try:
            groups = await self.redis.xinfo_groups(stream_name)
        except ResponseError as exc:
            # Only "the stream does not exist yet" means an empty backlog. Any other server error,
            # and every connection/timeout error (not ResponseError subclasses), propagates so the
            # gateway's backpressure can never silently switch off.
            if "no such key" in str(exc).lower():
                return 0
            raise
        if not groups:
            return int(await self.redis.xlen(stream_name))
        group = groups[0]
        lag = group.get("lag")
        pending = int(group.get("pending") or 0)
        if lag is None:
            return int(await self.redis.xlen(stream_name))
        return int(lag) + pending

    async def reap_stale_pending(self, stream_name: str, group_name: str, consumer_name: str,
                                 min_idle_ms: int, max_age_s: float) -> int:
        """Recover messages left pending by consumers that died (crashed worker / container).

        Without this, a crash leaves its delivered-but-unacknowledged messages in the group's
        pending list forever: ``get_queue_depth`` (lag + pending) never drains and least-loaded
        routing avoids the pool. Messages idle for ``min_idle_ms`` are claimed; those older than
        ``max_age_s`` (the gateway has already returned 504 for them) are moved to the DLQ and
        acknowledged. Returns the number of messages reaped.
        """
        reaped = 0
        start = "0-0"
        while True:
            res = await self.redis.xautoclaim(stream_name, group_name, consumer_name, min_idle_ms, start, count=100)
            start, claimed = res[0], res[1]
            now = time.time()
            for message_id, fields in claimed:
                if not fields:
                    continue  # entry already deleted
                try:
                    received = datetime.fromisoformat(str(fields.get("enqueued_at", ""))).timestamp()
                except (ValueError, TypeError):
                    received = 0.0  # unknown age: treat as expired
                if now - received >= max_age_s:
                    await self.move_to_dlq(stream_name, dict(fields), "consumer_died")
                    await self.redis.xack(stream_name, group_name, message_id)
                    reaped += 1
            if start in ("0-0", b"0-0") or not claimed:
                return reaped

    async def move_to_dlq(self, original_stream: str, payload: Dict[str, Any], reason: str):
        dlq_name = f"{original_stream}_dlq"
        dlq_payload = payload.copy()
        dlq_payload["dlq_reason"] = reason
        dlq_payload["dlq_timestamp"] = time.time()
        await self.enqueue(dlq_name, dlq_payload)
        logger.warning("message_moved_to_dlq", original_stream=original_stream, dlq_name=dlq_name, reason=reason)

    async def check_idempotency(self, request_id: str) -> bool:
        # Returns True if this is the first time we see this request, False if it's a duplicate
        key = f"processed:{request_id}"
        result = await self.redis.set(key, "1", nx=True, ex=86400) # expire in 1 day
        return bool(result)
        
    async def publish_heartbeat(self, worker_id: str, heartbeat_data: Dict[str, Any]):
        # default=str: heartbeat timestamps are datetimes, which json cannot encode natively
        await self.redis.hset("worker_heartbeats", worker_id, json.dumps(heartbeat_data, default=str))
        
    async def get_worker_heartbeats(self) -> Dict[str, Any]:
        data = await self.redis.hgetall("worker_heartbeats")
        active_workers = {}
        for k, v in data.items():
            hb = json.loads(v)
            # Check expiry (naive assumption: heartbeat timestamp + timezone logic might be tricky, let's use local ingestion time or trust worker time)
            # Actually, `timestamp` in heartbeat is an ISO string. Let's just trust it or use a separate redis expiring key.
            # For robustness, let's use a redis key with expiry instead of hset for better TTL handling.
            active_workers[k] = hb
        return active_workers

    async def ping(self):
        return await self.redis.ping()

    async def register_worker(self, pool_name: str, worker_id: str, state: str):
        from datetime import datetime, timezone
        await self.redis.hset("worker_registry", worker_id, json.dumps({
            "pool": pool_name,
            "state": state,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }))

    async def deregister_worker(self, worker_id: str):
        await self.redis.hdel("worker_registry", worker_id)

    async def get_worker_registry(self):
        data = await self.redis.hgetall("worker_registry")
        return {k: json.loads(v) for k, v in data.items()}

redis_manager = RedisQueueManager()
