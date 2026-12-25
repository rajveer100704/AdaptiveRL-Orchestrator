# Implementation status

Single source of truth for what works. Categories:

* **Implemented and tested**: code exists and automated tests exercise its behaviour.
* **Implemented, not fully validated**: code exists, has been read or unit-tested in part, but has not
  run end-to-end in its real environment.
* **Partially implemented**: some of the described behaviour exists, some does not.
* **Planned**: not implemented. Nothing in this category is claimed anywhere else.

Last validated: 2026-12-25, Windows 11, Python 3.11.0 (venv), CPU only; Linux via GitHub Actions.

## Implemented and tested

| Capability | Where | Evidence |
|---|---|---|
| Canonical cluster simulator (`cluster-sim-v1`): request-level FIFO multi-slot queues per pool, LRU model caches, lifecycle PROVISIONING / WARMING / ACTIVE / DRAINING / TERMINATED / FAILED, heartbeats, request timeouts, bounded queues, modeled cost | `rl/cluster_sim.py` | `tests/test_cluster_sim.py` (18 behavioural tests) |
| Worker failures: crash, correlated crash, stall, background random crashes, provisioning failures and timeout, heartbeat-detection lag, auto-restart | `rl/cluster_sim.py`, `rl/scenarios.py` | `tests/test_cluster_sim.py`, `tests/test_chaos_failure.py` |
| Provisioning delays: constant 30 s / 15 s baseline preserved; log-normal delayed-provisioning family; common random numbers per spawn | `configs/scenarios/`, `rl/scenarios.py` | `tests/test_worker_lifecycle.py`, `tests/test_determinism.py` |
| Traffic: sinusoid, ramp, burst, sustained burst, drop, repeated bursts, popularity shift | `rl/scenarios.py` | `tests/test_determinism.py`, `tests/test_cluster_sim.py` |
| Determinism and seed separation (workload / failure / provisioning / policy streams from `SeedSequence`), trace hashing | `rl/scenarios.py`, `rl/environment.py`, `rl/capacity_environment.py` | `tests/test_determinism.py` |
| Gym environments seeded through `self.np_random` (spaces unchanged, checkpoints still load) | `rl/environment.py` (routing-v1.1), `rl/capacity_environment.py` (capacity-v1.1) | `tests/test_determinism.py`, `tests/test_policies.py` |
| Frozen-checkpoint inference in NumPy, bit-equal argmax to SB3 `PPO.predict` | `rl/policies.py` | `tests/test_policies.py` |
| Checkpoint identity (sha256, metadata sidecar, "training seed not recorded" when absent) | `rl/policies.py` | `tests/test_policies.py` |
| Baselines: random, round robin, least loaded, cache aware, threshold autoscaler, static capacity; PPO routing; PPO capacity; hierarchical | `routing/policy_core.py`, `rl/policies.py` | `tests/test_policies.py` |
| Unified metrics (latency, throughput, cost, modeled utilisation, capacity, backlog, reliability, scaling) with definitions table | `evaluation/metrics.py` | `tests/test_metrics.py` |
| Statistics: bootstrap CI, paired bootstrap, exact sign-flip permutation, Holm, Cohen's d_z, rank-biserial, Pareto front | `evaluation/stats.py` | `tests/test_stats.py` |
| Experiment runner: config-driven, resumable, cache by full identity, append-only JSONL, manifest | `evaluation/runner.py`, `evaluation/cli.py` | `tests/test_runner.py`; smoke (36 episodes) and main (720 episodes) runs |
| Aggregation with integrity checks; report with 18 figures | `evaluation/aggregate.py`, `evaluation/report.py` | `tests/test_runner.py`; `benchmarks/results/reports/main/report.md` |
| Policy regression gate with guardrails, safe rejection, hash-checked promotion, archive for rollback; loads v1 and v2 checkpoints by observation version; `--seed-start` | `rl/pipeline.py` | `tests/test_pipeline.py`; Phase 2: two real candidate-vs-active runs on seeds 3000-3009, both REJECT (`benchmarks/results/reports/regression/regression_{routing_20261216T075110Z,capacity_20261216T075553Z}.json`) |
| Phase 2 training environments on the evaluation simulator (routing with model-based immediate reward; capacity), observation v2, randomized training scenarios | `rl/sim_env.py`, `rl/train_sim.py` | `tests/test_sim_env.py` (env reproduces `ClusterSimulator.run()` exactly; reward accounting); 5 candidates trained (`models/candidates/`) |
| Pre-registered candidate selection with guardrails | `evaluation/select_candidates.py` | `tests/test_select_candidates.py`; `benchmarks/results/aggregated/candidates_validation_partial/selection.json` |
| PPO failure diagnostics | `rl/diagnostics.py` | `benchmarks/results/reports/ppo_investigation/diagnostics.json`, `docs/ppo_investigation.md` |
| Training scripts refuse to overwrite checkpoints, record seed/config sidecar | `rl/train.py`, `rl/train_capacity.py`, `rl/training_utils.py`, `rl/train_sim.py` | `tests/test_training_safety.py`; Phase 2 sidecars in `models/candidates/*.meta.json` |
| Live-path fixes: router health matching, heartbeat serialisation, queue depth (lag + pending), initial workers, cache-aware router, configurable epsilon | `routing/`, `broker/redis_manager.py`, `workers/` | `tests/test_gateway_components.py`, `tests/test_routing.py` (Redis mocked) |
| Autoscaler syntax error fixed; `decide()` cycle | `scaling/autoscaler.py` | `tests/test_gateway_components.py` (Redis mocked) |
| Live benchmark metric summary (all-sample percentiles, completion-based throughput) | `benchmarks/evaluate_temporal.py` | `tests/test_live_benchmark.py` |
| Lint (Ruff), types (mypy on simulation/evaluation packages), Bandit | `pyproject.toml` | run locally: all pass (see final report) |
| GitHub Actions `ci.yml` (Ruff, mypy, tests on Python 3.11 and 3.13 on ubuntu-latest with torch 2.13.0+cpu, smoke experiment, Compose config) and `security.yml` (dependency audit), SHA-pinned actions | `.github/workflows/` | running on GitHub since 2026-12-16; all CI and Security runs on `main` and `research/fallback-ranking-followup` pass since the Pillow fix (PR #2), e.g. 264 tests passed on both Python versions on 2026-12-25 |
| Eligible-pool routing: masked PPO router (`ppo_masked`) and fallback routers R0-R3 (uniform random wrapper, policy-logit rank, least loaded, fixed priority) with per-decision logs and decision-stream hashes | `rl/masked_router.py`, `rl/fallback_routers.py` | `tests/test_fallback_routers.py`; G0 gate: 64/64 regression episodes identical to the frozen holdout (`benchmarks/results/followup_g0/reports/g0_gate.json`) |
| Episode instrumentation: count-level topology snapshots, capacity-action recording and action replay (`ReplayScaler`), per-episode sidecars | `rl/episode_instrumentation.py`, `evaluation/runner.py` | G0 and D12: 330/330 R0 self-replays bit-identical to their sources, 100 % topology agreement |
| Segmented resumable runs with registered start/stop guards (disk, RAM, other processes) and structural stop | `scripts/run_followup_segments.py`, `evaluation/runner.py` | `tests/test_followup_segments.py`; 5,600-episode holdout resumed across interruptions with 0 duplicate keys |
| Pre-registered follow-up analysis: exact sign-flip test, hierarchical bootstrap, Holm, acceptance rules, harm guards, topology check | `evaluation/followup_stats.py`, `evaluation/followup_analysis.py` | `tests/test_followup_stats.py`, `tests/test_followup_analysis.py`; results in `docs/fallback_ranking_followup_results.md` |

## Implemented, not fully validated

| Capability | Gap |
|---|---|
| Docker images and Compose stack (gateway, worker-manager, autoscaler, Redis, Postgres, Prometheus, Grafana, Jaeger) | `docker compose config` validates. Phase 2: three image builds failed (BuildKit EOF twice, a download timeout once) under host memory pressure; **no image was built and the stack was never run**. `benchmarks/live_validation.py` exists but has never been executed |
| Live benchmark replay `benchmarks/evaluate_temporal.py` | metric function unit-tested; never run against a live stack |
| Live PPO autoscaler | Phase 2 aligned its observation with the training env (`rl/capacity_feature_extractor.py`, test-asserted); never run live. No v2 (candidate) checkpoint support in the live services |
| Phase 2 candidate retraining | only 3 routing + 2 capacity seeds; capacity seed 23 and the budget control (31-33) were not produced (memory pressure); capacity critics did not learn. Both selected candidates were rejected by the guardrails |
| torch 2.13.0 / setuptools 84.2.1 lock upgrade | `uv lock --check` passes; pip-audit clean for auditable packages (the torch+cpu wheel cannot be audited; `torch==2.13.0` and `setuptools==84.2.1` audited separately, clean). **Checked on Windows** in a separate environment (Windows, Python 3.11.0, torch 2.13.0+cpu, setuptools 84.2.1, SB3 2.8.0, gymnasium 1.2.3, NumPy 2.4.4): 145 tests passed, 0 skipped, 0 failed; Ruff and mypy (15 files) pass; all 8 checkpoints load, and the 7 with a matching environment give actions identical to torch 2.11 over 300 deterministic predictions each (`ppo_v1` deserializes only). **Linux CI** (ubuntu-latest, torch 2.13.0+cpu) now passes the test suite on Python 3.11 and 3.13. **Not verified:** re-running experiments or training under torch 2.13, Docker. All reported results were produced with torch 2.11.0+cpu, which the `.venv` still uses. See `docs/security.md` |

## Partially implemented

| Capability | What exists | What is missing |
|---|---|---|
| Distributed tracing | gateway and autoscaler spans; B3 context injected at enqueue; the worker pool manager extracts it and opens `worker.process_task` with it as parent (code + unit test) | end-to-end continuity in Jaeger **never observed** (live stack not run); worker metrics not scraped |
| Worker metrics | metric objects defined in `shared/metrics.py` | worker manager has no `/metrics` endpoint; Prometheus scrapes the gateway only |
| Live failure handling | retries, DLQ, heartbeat-based health filtering | no live crash/stall injection; failure scenarios exist only in the simulator |
| Hierarchical PPO | both checkpoints run together in simulation | policies were trained separately in different environments and are not co-adapted (see benchmark report) |

## Planned (not implemented)

* Real model execution in workers (currently `asyncio.sleep` of a modeled latency).
* Kubernetes backend, forecasting features, SLO-constrained rewards, multi-region control.
* Rendered PNG/SVG copies of the Mermaid diagrams.
* A recorded demo video (only a storyboard exists: `docs/demo/storyboard.md`).
