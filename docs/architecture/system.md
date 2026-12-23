# System architecture (live Docker path)

```mermaid
flowchart LR
    client([HTTP client / benchmarks/evaluate_temporal.py])
    subgraph gw[gateway container - gateway/main.py]
        api[POST /infer<br/>x-routing-policy header]
        routers[routers:<br/>ppo_v2 - routing/rl_router.py<br/>least_loaded_v1, round_robin_v1, random_v1,<br/>cache_aware_v1 - routing/baselines.py<br/>static_v1 - routing/static_router.py]
        bp{queue depth >= 1000?<br/>lag + pending}
        api --> routers --> bp
    end
    subgraph redis[redis container]
        streams[(Streams<br/>queue_cpu / queue_gpu / queue_quantized<br/>consumer groups)]
        results[(hash inference_results)]
        hb[(hash worker_heartbeats)]
        reg[(worker registry)]
        cmds[(list scaling_commands)]
        dlq[(DLQ streams)]
    end
    subgraph wm[worker-manager container - workers/worker_pool_manager.py]
        pools[SimulatedWorker tasks per pool<br/>PROVISIONING 30s -> WARMING 15s -> ACTIVE]
    end
    subgraph as[autoscaler container - scaling/autoscaler.py]
        cap[PPO capacity policy<br/>models/ppo_capacity_v1.zip<br/>every 5 s]
    end
    pg[(postgres<br/>request records)]

    client --> api
    bp -- yes --> r503[503 backpressure]
    bp -- no: XADD --> streams
    streams -- XREADGROUP --> pools
    pools -- result --> results
    results -- poll until 5 s timeout --> api
    api -- 200 / 504 --> client
    pools -- heartbeat every 5 s --> hb
    pools -- state --> reg
    pools -. failures .-> dlq
    hb & reg & streams --> routers
    hb & reg & streams --> cap
    cap -- SPAWN / TERMINATE --> cmds --> pools
    api --> pg
```

Notes grounded in the code:

* Queue depth is consumer-group `lag + pending` (`broker/redis_manager.get_queue_depth`), not `XLEN`
  (which counts every entry ever added and made the gateway reject all traffic after 1000 requests).
* Routers only consider workers whose heartbeat is fresh and whose state is `ACTIVE`/`healthy`
  (`routing/static_router.healthy_queues_from_heartbeats`).
* The worker manager starts `INITIAL_POOL_WORKERS` (compose: one per pool); before this fix it started
  none, so every request timed out.
* Worker "inference" is simulated (`asyncio.sleep` of a modeled latency); there is no real model
  execution in this repository.
