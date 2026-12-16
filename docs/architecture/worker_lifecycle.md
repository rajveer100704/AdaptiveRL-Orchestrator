# Worker lifecycle state machine

Canonical implementation: `rl/cluster_sim.py` (simulated results). The live worker manager
(`workers/worker_pool_manager.py`) implements PROVISIONING -> WARMING -> ACTIVE -> DRAINING ->
TERMINATED with the same baseline delays, but not FAILED or STALLED.

```mermaid
stateDiagram-v2
    [*] --> PROVISIONING: spawn (pool below max 10,<br/>30 s cooldown elapsed)
    PROVISIONING --> WARMING: provisioning delay<br/>(baseline constant 30 s;<br/>delayed_provisioning: lognormal median 75 s)
    PROVISIONING --> FAILED: provisioning failure draw<br/>or exceeds 180 s timeout
    WARMING --> ACTIVE: warm-up (baseline 15 s)
    ACTIVE --> DRAINING: terminate<br/>(fewest in-flight, newest first)
    ACTIVE --> ACTIVE: stall event (flag stalled_until:<br/>no new work starts, in-flight work delayed, not lost)
    ACTIVE --> FAILED: crash<br/>(its in-flight requests fail; pool queue is kept)
    DRAINING --> TERMINATED: in-flight work finished
    FAILED --> PROVISIONING: auto-restart after 10 s<br/>(if enabled)
    FAILED --> [*]
    TERMINATED --> [*]
```

* Stall is modelled as a flag on an ACTIVE worker, not as a separate state.
* A crash is not visible to routers immediately: the worker keeps being routed to until its heartbeat
  is older than 15 s (`heartbeat_timeout_s`), reproducing detection lag.
* Cost accrues in PROVISIONING, WARMING, ACTIVE (busy/idle split) and DRAINING; each spawn costs 1 CU.
* Every spawn uses the k-th pre-drawn provisioning outcome for that pool (common random numbers),
  so two strategies that spawn the same number of workers see the same delays and failures.
