# Failure recovery flow (simulated)

```mermaid
sequenceDiagram
    autonumber
    participant T as Scenario trace<br/>(failure stream)
    participant W as Worker
    participant HB as Heartbeat registry
    participant R as Router
    participant S as Scaler
    T->>W: crash at t (scheduled or background Poisson)
    W-->>W: state FAILED, its in-flight requests -> failed_crash<br/>(pool FIFO queue is kept)
    Note over HB: last heartbeat stays at t - (t mod 5)
    R->>W: still routes to it (heartbeat fresh)<br/>requests fail
    HB-->>R: heartbeat age > 15 s -> worker excluded
    alt auto_restart
        W->>W: restart after 10 s -> PROVISIONING -> WARMING -> ACTIVE
    end
    S->>S: threshold or PPO observes lost capacity
    S->>W: optional spawn (subject to cooldown and max)
    Note over R,S: recovery_time = time until the pool's ACTIVE worker count is back<br/>to its pre-crash level (censored at episode end, counted in recovery_censored)
```

Failure types available in scenarios (`rl/scenarios.py`): scheduled `crash`, `correlated_crash`
(several workers of a pool at once) and `stall` (temporarily stops starting work), background
`random_crash` (Poisson, rate per worker-hour) and provisioning failures (probability per spawn,
plus a 180 s provisioning timeout). Scaler-initiated termination drains rather than fails. Each is covered by a
behavioural test in `tests/test_cluster_sim.py` and `tests/test_chaos_failure.py`.
