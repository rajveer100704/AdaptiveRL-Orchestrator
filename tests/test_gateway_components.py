"""Live-path components (no Redis server needed): health checks, queue depth, routers, autoscaler."""

import json
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from broker.redis_manager import RedisQueueManager
from routing.static_router import healthy_queues_from_heartbeats, queue_for_worker
from shared.schemas import InferenceRequest, WorkerHeartbeat, WorkerState

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def hb(status="healthy", age_s=1.0, state="ACTIVE"):
    return {"status": status, "state": state, "timestamp": (NOW - timedelta(seconds=age_s)).isoformat()}


def test_queue_for_worker_supports_pool_manager_and_legacy_ids():
    assert queue_for_worker("worker-cpu-1a2b3c4d") == "queue_cpu"
    assert queue_for_worker("worker-quantized-1") == "queue_quantized"
    assert queue_for_worker("worker-gpu-1") == "queue_gpu"
    assert queue_for_worker("worker-small") == "queue_small"
    assert queue_for_worker("mystery") is None


def test_healthy_queues_accepts_pool_manager_heartbeats():
    beats = {"worker-cpu-aaaa": hb(), "worker-gpu-bbbb": hb(status="active"), "worker-quantized-c": hb(age_s=30)}
    assert healthy_queues_from_heartbeats(beats, NOW, 15) == {"queue_cpu", "queue_gpu"}


def test_healthy_queues_excludes_draining_and_failed_heartbeats():
    beats = {"worker-cpu-a": hb(state="DRAINING"), "worker-gpu-b": hb(status="failed"), "worker-quantized-c": hb()}
    assert healthy_queues_from_heartbeats(beats, NOW, 15) == {"queue_quantized"}


def test_heartbeat_serialization_round_trip():
    h = WorkerHeartbeat(worker_id="worker-cpu-1", status="healthy", state=WorkerState.ACTIVE, active_requests=1,
                        max_concurrency=8, avg_latency_ms=300.0, loaded_models=["model_tiny"])
    with pytest.raises(TypeError):
        json.dumps(h.model_dump())  # the original bug: datetime is not JSON serialisable
    payload = json.loads(json.dumps(h.model_dump(mode="json")))
    assert healthy_queues_from_heartbeats({"worker-cpu-1": payload}, datetime.now(timezone.utc), 15) == {"queue_cpu"}


@pytest.mark.asyncio
async def test_publish_heartbeat_tolerates_datetime_values():
    mgr = RedisQueueManager()
    mgr.redis = MagicMock()
    mgr.redis.hset = AsyncMock()
    await mgr.publish_heartbeat("w", {"timestamp": NOW})
    stored = mgr.redis.hset.call_args.args[2]
    assert "2026-01-01" in stored


@pytest.mark.asyncio
async def test_queue_depth_is_backlog_not_stream_length():
    mgr = RedisQueueManager()
    mgr.redis = MagicMock()
    mgr.redis.xinfo_groups = AsyncMock(return_value=[{"name": "group_cpu", "lag": 3, "pending": 2}])
    mgr.redis.xlen = AsyncMock(return_value=5000)  # lifetime entries, must not be used
    assert await mgr.get_queue_depth("queue_cpu") == 5


@pytest.mark.asyncio
async def test_queue_depth_fallbacks():
    mgr = RedisQueueManager()
    mgr.redis = MagicMock()
    from redis.exceptions import ResponseError

    mgr.redis.xinfo_groups = AsyncMock(side_effect=ResponseError("no such key"))
    assert await mgr.get_queue_depth("missing") == 0
    # connection problems must propagate: returning 0 would silently disable backpressure
    mgr.redis.xinfo_groups = AsyncMock(side_effect=ConnectionError("redis down"))
    with pytest.raises(ConnectionError):
        await mgr.get_queue_depth("queue_cpu")
    from redis.exceptions import ConnectionError as RedisConnectionError
    from redis.exceptions import TimeoutError as RedisTimeoutError

    for exc in (RedisConnectionError("refused"), RedisTimeoutError("timeout"),
                ResponseError("WRONGTYPE Operation against a key holding the wrong kind of value"),
                ResponseError("NOAUTH Authentication required")):
        mgr.redis.xinfo_groups = AsyncMock(side_effect=exc)
        with pytest.raises(type(exc)):
            await mgr.get_queue_depth("queue_cpu")
    mgr.redis.xinfo_groups = AsyncMock(return_value=[{"name": "g", "lag": None, "pending": 0}])
    mgr.redis.xlen = AsyncMock(return_value=7)
    assert await mgr.get_queue_depth("old_redis") == 7


@pytest.mark.asyncio
async def test_cache_aware_router_prefers_warm_pool(mocker):
    from routing.baselines import CacheAwareRouter

    mocker.patch("routing.static_router.static_router.get_healthy_queues", new_callable=AsyncMock,
                 return_value={"queue_cpu", "queue_gpu"})
    mocker.patch("broker.redis_manager.redis_manager.get_worker_heartbeats", new_callable=AsyncMock, return_value={
        "worker-cpu-1": {"active_requests": 0, "max_concurrency": 8, "loaded_models": []},
        "worker-gpu-1": {"active_requests": 1, "max_concurrency": 4, "loaded_models": ["model_large"]},
    })
    mocker.patch("broker.redis_manager.redis_manager.get_queue_depth", new_callable=AsyncMock, return_value=0)
    d = await CacheAwareRouter().route(InferenceRequest(payload={}, model_name="model_large"))
    assert d.queue_name == "queue_gpu" and d.policy_version == "cache_aware_v1"


@pytest.mark.asyncio
async def test_round_robin_router_cycles(mocker):
    from routing.baselines import RoundRobinRouter

    mocker.patch("routing.static_router.static_router.get_healthy_queues", new_callable=AsyncMock,
                 return_value={"queue_cpu", "queue_gpu"})
    r = RoundRobinRouter()
    picks = [(await r.route(InferenceRequest(payload={}))).queue_name for _ in range(4)]
    assert picks == ["queue_cpu", "queue_gpu", "queue_cpu", "queue_gpu"]


@pytest.mark.asyncio
async def test_autoscaler_pushes_commands_from_policy(mocker):
    from scaling.autoscaler import AutoscalerDaemon

    daemon = AutoscalerDaemon(model_path="does-not-exist.zip")
    daemon.model = MagicMock()
    daemon.model.predict = MagicMock(return_value=(np.array([[2, 1, 0]]), None))
    mocker.patch("broker.redis_manager.redis_manager.get_queue_depth", new_callable=AsyncMock, return_value=0)
    mocker.patch("broker.redis_manager.redis_manager.get_worker_registry", new_callable=AsyncMock, return_value={})
    mocker.patch("broker.redis_manager.redis_manager.get_worker_heartbeats", new_callable=AsyncMock, return_value={})
    push = mocker.patch("broker.redis_manager.redis_manager.redis")
    push.rpush = AsyncMock()
    cmds = await daemon.decide()
    assert cmds == [{"pool": "cpu", "action": "SPAWN"}, {"pool": "quantized", "action": "TERMINATE"}]
    assert push.rpush.await_count == 2


@pytest.mark.asyncio
async def test_autoscaler_without_model_does_nothing(mocker):
    from scaling.autoscaler import AutoscalerDaemon

    mocker.patch("broker.redis_manager.redis_manager.get_queue_depth", new_callable=AsyncMock, return_value=0)
    mocker.patch("broker.redis_manager.redis_manager.get_worker_registry", new_callable=AsyncMock, return_value={})
    mocker.patch("broker.redis_manager.redis_manager.get_worker_heartbeats", new_callable=AsyncMock, return_value={})
    assert await AutoscalerDaemon(model_path="does-not-exist.zip").decide() == []


@pytest.mark.asyncio
async def test_pool_manager_initial_topology_and_terminate(mocker):
    from workers.worker_pool_manager import WorkerPoolManager

    mocker.patch("workers.worker_pool_manager.WorkerInstance.start", new_callable=AsyncMock)
    mgr = WorkerPoolManager()
    ids = await mgr.start_initial_workers("cpu=2, gpu=1")
    assert len(ids) == 3 and sum(i.startswith("worker-cpu-") for i in ids) == 2
    # only ACTIVE workers can be terminated; freshly spawned ones are PROVISIONING
    assert await mgr.terminate_worker("cpu") is None
    first = mgr.workers[ids[0]]
    first.state = WorkerState.ACTIVE
    assert await mgr.terminate_worker("cpu") == ids[0] and first.terminate_flag


@pytest.mark.asyncio
async def test_reaper_dlqs_expired_pending_messages():
    from datetime import datetime, timedelta, timezone

    mgr = RedisQueueManager()
    mgr.redis = MagicMock()
    old = (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat()
    fresh = datetime.now(timezone.utc).isoformat()
    mgr.redis.xautoclaim = AsyncMock(return_value=["0-0", [("1-0", {"request_id": "a", "enqueued_at": old}),
                                                           ("2-0", {"request_id": "b", "enqueued_at": fresh}),
                                                           ("3-0", {})], []])
    mgr.redis.xack = AsyncMock()
    mgr.move_to_dlq = AsyncMock()
    assert await mgr.reap_stale_pending("queue_cpu", "group_cpu", "reaper", 10000, 5.0) == 1
    mgr.move_to_dlq.assert_awaited_once()
    mgr.redis.xack.assert_awaited_once_with("queue_cpu", "group_cpu", "1-0")


@pytest.mark.asyncio
async def test_static_router_targets_existing_pools(mocker):
    from routing.static_router import StaticRouter

    r = StaticRouter()
    mocker.patch.object(r, "get_healthy_queues", new_callable=AsyncMock,
                        return_value={"queue_cpu", "queue_gpu", "queue_quantized"})
    heavy = await r.route(InferenceRequest(payload={"complexity": 0.9}))
    light = await r.route(InferenceRequest(payload={"complexity": 0.1}))
    assert (heavy.queue_name, light.queue_name) == ("queue_gpu", "queue_cpu")
    mocker.patch.object(r, "get_healthy_queues", new_callable=AsyncMock, return_value={"queue_quantized", "queue_cpu"})
    assert (await r.route(InferenceRequest(payload={"complexity": 0.9}))).queue_name == "queue_cpu"


def test_worker_trace_carrier_survives_json_decoding():
    """consume() JSON-decodes fields; the worker must hand the propagator string values."""
    from opentelemetry import trace
    from opentelemetry.propagators.b3 import B3MultiFormat

    payload = {"x-b3-traceid": "4bf92f3577b34da6a3ce929d0e0e4736", "x-b3-spanid": "00f067aa0ba902b7",
               "x-b3-sampled": 1, "request_id": "r"}  # sampled decoded to int, as consume() does
    carrier = {k: str(v) for k, v in payload.items() if k.startswith("x-b3-")}
    ctx = B3MultiFormat().extract(carrier)
    sc = trace.get_current_span(ctx).get_span_context()
    assert sc.is_valid and sc.trace_flags.sampled
    assert format(sc.trace_id, "032x") == "4bf92f3577b34da6a3ce929d0e0e4736"


def test_live_capacity_features_match_training_definition():
    """The live autoscaler must feed ppo_capacity_v1 the training env's feature definitions."""
    from rl.capacity_feature_extractor import capacity_feature_extractor
    from routing.policy_core import capacity_observation

    registry = {"worker-cpu-a": {"pool": "cpu", "state": "ACTIVE"}, "worker-cpu-b": {"pool": "cpu", "state": "WARMING"},
                "worker-gpu-a": {"pool": "gpu", "state": "ACTIVE"}, "worker-quantized-a": {"pool": "quantized",
                                                                                         "state": "DRAINING"}}
    heartbeats = {"worker-cpu-a": {"active_requests": 50, "max_concurrency": 50}}
    obs = capacity_feature_extractor.extract({"queue_cpu": 30, "queue_gpu": 0, "queue_quantized": 7}, registry, heartbeats)
    assert obs.shape == (1, 15)
    assert np.allclose(obs[0], capacity_observation([1, 1, 0], [1, 0, 0], [30, 0, 7]))
    assert obs[0][1] == pytest.approx(30 / 50)  # backlog per 50 req of active capacity, not heartbeat busy share


@pytest.mark.asyncio
@pytest.mark.parametrize("server_reply,expect_zero", [
    ("ERR no such key", True),                                                    # stream not created yet
    ("WRONGTYPE Operation against a key holding the wrong kind of value", False),
    ("NOAUTH Authentication required.", False),                                   # -> AuthenticationError
    ("NOPERM this user has no permissions to run the 'xinfo' command", False),    # -> NoPermissionError
    ("ERR unknown command 'XINFO'", False),
])
async def test_queue_depth_uses_redis_py_error_mapping(server_reply, expect_zero):
    """Exceptions exactly as redis-py's parser builds them from real server replies: only a missing
    stream means an empty backlog; every other error must reach the caller (backpressure stays on)."""
    from redis._parsers.base import BaseParser

    exc = BaseParser.__new__(BaseParser).parse_error(server_reply)
    mgr = RedisQueueManager()
    mgr.redis = MagicMock()
    mgr.redis.xinfo_groups = AsyncMock(side_effect=exc)
    if expect_zero:
        assert await mgr.get_queue_depth("queue_cpu") == 0
    else:
        with pytest.raises(type(exc)):
            await mgr.get_queue_depth("queue_cpu")


@pytest.mark.asyncio
async def test_reaper_pages_through_autoclaim_and_expires_unparseable_ages():
    """XAUTOCLAIM is paged by cursor; a message whose enqueue time cannot be parsed has unknown age
    and is treated as expired (the gateway has long returned 504 for it)."""
    from datetime import datetime, timezone

    mgr = RedisQueueManager()
    mgr.redis = MagicMock()
    fresh = datetime.now(timezone.utc).isoformat()
    mgr.redis.xautoclaim = AsyncMock(side_effect=[
        ["5-0", [("1-0", {"request_id": "a", "enqueued_at": "not-a-date"})], []],   # page 1, cursor continues
        ["0-0", [("2-0", {"request_id": "b", "enqueued_at": fresh}),
                 ("3-0", {"request_id": "c"})], []],                                 # page 2, no timestamp
    ])
    mgr.redis.xack = AsyncMock()
    mgr.move_to_dlq = AsyncMock()
    assert await mgr.reap_stale_pending("queue_gpu", "group_gpu", "reaper", 10000, 5.0) == 2
    assert mgr.redis.xautoclaim.await_count == 2
    assert mgr.redis.xautoclaim.await_args_list[1].args[4] == "5-0"  # second page starts at the cursor
    acked = [c.args[2] for c in mgr.redis.xack.await_args_list]
    assert acked == ["1-0", "3-0"]  # the fresh message stays pending for its live consumer


@pytest.mark.asyncio
async def test_move_to_dlq_keeps_payload_and_records_reason():
    mgr = RedisQueueManager()
    mgr.enqueue = AsyncMock()
    payload = {"request_id": "r1", "model_name": "model_tiny"}
    await mgr.move_to_dlq("queue_cpu", payload, "consumer_died")
    stream, sent = mgr.enqueue.await_args.args
    assert stream == "queue_cpu_dlq"
    assert sent["request_id"] == "r1" and sent["dlq_reason"] == "consumer_died" and "dlq_timestamp" in sent
    assert "dlq_reason" not in payload  # caller's dict not mutated
