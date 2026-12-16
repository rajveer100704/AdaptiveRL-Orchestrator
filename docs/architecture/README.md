# Architecture diagrams

Mermaid sources (rendered natively by GitHub). Each diagram names the module that implements it;
if code and diagram disagree, the code is authoritative and the diagram is a bug.

| Diagram | File | Implemented in |
|---|---|---|
| System architecture (live Docker path) | [system.md](system.md) | `gateway/`, `broker/`, `workers/`, `scaling/`, `docker/` |
| Hierarchical control (routing x capacity) | [hierarchical_control.md](hierarchical_control.md) | `rl/policies.py`, `routing/policy_core.py`, `rl/cluster_sim.py` |
| Worker lifecycle state machine | [worker_lifecycle.md](worker_lifecycle.md) | `rl/cluster_sim.py` (canonical), `workers/worker_pool_manager.py` (live) |
| Experiment pipeline | [experiment_pipeline.md](experiment_pipeline.md) | `evaluation/`, `rl/scenarios.py`, `configs/` |
| Failure recovery flow | [failure_recovery.md](failure_recovery.md) | `rl/cluster_sim.py`, `rl/scenarios.py` |
| Observability flow | [observability.md](observability.md) | `shared/metrics.py`, `shared/tracing.py`, `docker/` |

There are two execution paths and the diagrams keep them apart:

* **Simulated path** (all reported results): `rl/cluster_sim.py` replays seeded scenario traces in
  1-second ticks; no Redis, no Docker, no wall clock.
* **Live path** (demonstration and integration): FastAPI gateway, Redis Streams and an in-process
  simulated worker pool inside Docker Compose. Live measurements are labelled `live_docker` and
  are never mixed with simulated results.

PNG/SVG renders are not committed: no Mermaid renderer (`mmdc`) is installed in this environment.
