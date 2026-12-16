# Hierarchical control: routing x capacity

Two independent policies at two time scales. Neither observes the other's action; they interact only
through cluster state. This is the structure evaluated in the 2x2 ablation
(`ll_threshold`, `ppo_threshold`, `ll_ppo_capacity`, `hierarchical_ppo`).

```mermaid
flowchart TB
    subgraph fast[Per request - routing]
        obs_r[14-dim observation<br/>routing/policy_core.routing_observation<br/>queue depth, load, warm flag per pool,<br/>model id one-hot, complexity] --> pr{router}
        pr -->|ppo| ppo_r[NumpyMlpPolicy<br/>models/ppo_v2.zip<br/>Discrete 3: cpu / gpu / quantized]
        pr -->|heuristic| heur[random / round_robin /<br/>least_loaded / cache_aware]
        ppo_r & heur --> elig{chosen pool has a<br/>visible healthy worker?}
        elig -- no --> fb[fallback: random eligible pool<br/>counted as router_fallbacks]
    end
    subgraph slow[Every 1 s decision tick - capacity<br/>spawns rate-limited by 30 s per-pool cooldown]
        obs_c[15-dim observation<br/>routing/policy_core.capacity_observation<br/>per pool: active, pending, queue,<br/>utilisation, cache feature] --> pc{scaler}
        pc -->|ppo| ppo_c[NumpyMlpPolicy<br/>models/ppo_capacity_v1.zip<br/>MultiDiscrete 3x3:<br/>terminate / noop / spawn per pool]
        pc -->|threshold| thr[ThresholdScalerConfig<br/>up >= 0.8 for 10 s, down <= 0.3 for 60 s]
        pc -->|static| st[no actions]
    end
    sim[(cluster state<br/>rl/cluster_sim.py)]
    elig -- yes --> sim
    fb --> sim
    ppo_c & thr --> sim
    sim --> obs_r
    sim --> obs_c
```

What the evaluation found about this interaction (see `benchmark_report.md`):

* The capacity checkpoint terminates the GPU worker at t=0 and grows CPU and quantized pools towards
  their maximum of 10 workers each, regardless of load.
* The routing checkpoint chooses the GPU pool for ~99 % of observations.
* Combined (`hierarchical_ppo`), most GPU-bound decisions hit an empty pool and are redirected by
  the fallback (2,300-4,900 fallbacks per 600 s episode). Its latency therefore comes from the capacity
  policy's over-provisioning, not from learned routing. The two policies were trained separately
  and are not co-adapted.

Inference uses a NumPy re-implementation of the SB3 MLP (`rl/policies.NumpyMlpPolicy`), verified to
give identical argmax actions to `PPO.predict(deterministic=True)` (`tests/test_policies.py`).
