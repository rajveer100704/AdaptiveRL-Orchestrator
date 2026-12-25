# Implementation audit (baseline: commit `37aa4bc`, 2026-12-14)

This audit records the state of the repository **before** the reproducible-evaluation work on
branch `research/reproducible-evaluation`. Every finding was verified by running code, reading the
file, or regenerating an artifact; the method is given for each. What was changed in response is
listed in [implementation_status.md](implementation_status.md).

> **Status after Phase 2 (2026-12-16).** The findings below describe the baseline and are kept as
> recorded. Since then: three routing and two capacity candidates were retrained in the simulator
> and **both selected candidates were rejected** (the capacity critics did not converge; the
> original-environment capacity control was not completed); the capacity feature skew in section 5
> was corrected in code and unit-tested, but not verified against running services; Docker
> integration was not validated. torch 2.13.0+cpu, now pinned in `uv.lock`, was checked on Windows
> with Python 3.11.0: 145 tests passed (0 failed, 0 skipped); all eight checkpoint archives loaded; the
> seven with a matching environment gave actions identical to torch 2.11 over 300 deterministic
> predictions each, with only float32-level probability differences; the orphan `ppo_v1` was only
> deserialized, so its policy compatibility is not established. Linux CI now passes the test suite
> under torch 2.13 (added 2026-12-25); training and experiment reproduction under torch 2.13, and Docker/live integration remain unverified; all benchmark and
> research results are torch 2.11 results.
> Details: [../benchmark_report.md](../benchmark_report.md) section 8 and [security.md](security.md).

## 1. Inventory

* 71 tracked files, about 2.5 k lines of Python: FastAPI gateway, Redis Streams broker, simulated
  worker pool manager, two Gymnasium environments (routing, capacity), SB3 PPO training scripts,
  heuristic routers, an autoscaler daemon, Docker Compose with Prometheus/Grafana/Jaeger.
* Three checkpoints (inspected by loading each with SB3 2.8.0 and hashing the file):

| file | sha256 (prefix) | obs space | action space | timesteps | matching env in repo |
|---|---|---|---|---|---|
| `models/ppo_v1.zip` | `3c897eec59f4214f` | Box (5,) | Discrete(2) | n/a | **none** (orphaned) |
| `models/ppo_v2.zip` | `472df9cbbcd8bec1` | Box (14,) | Discrete(3) | 57,344 | `rl/environment.py` |
| `models/ppo_capacity_v1.zip` | `96da3cc6118d320e` | Box (15,) | MultiDiscrete([3,3,3]) | 30,720 | `rl/capacity_environment.py` |

  All were saved with SB3 2.8.0, torch 2.11.0+cpu, Python 3.14.3 on Windows. **No training seed,
  configuration or training log was recorded** for any checkpoint.

## 2. Build, test and runtime status at baseline

| check | result | method |
|---|---|---|
| `pytest` | 8 passed | ran it |
| What the 8 tests checked | enum membership, schema construction, comparisons of local constants (e.g. `queue_depth = 500; assert 500 > 100`, a crash "simulated" by deleting a dict key) and routers with mocked Redis; no test exercised a real failure, the environments, or a checkpoint | read `tests/` at `37aa4bc` |
| `python -m compileall` | **failed**: `scaling/autoscaler.py` line 32 `SyntaxError: expected 'except' or 'finally' block` | ran it |
| Consequence | the autoscaler (PPO capacity control in the live stack) could never start | |
| Docker images | `docker/Dockerfile.*` `COPY queue/` (directory does not exist) and omit `broker/`, `rl/`, `models/`, `scaling/` | read files; build would fail at `COPY` |
| `docker/prometheus.yml` | scrapes `worker-small`, `worker-large`; no such services exist | compared with compose |
| `docker-compose.yml` | obsolete `version:` key; autoscaler service absent | read file |
| Makefile | uses PowerShell `$env:` syntax inside make recipes (works in neither shell); `make clean` deleted `models/*.zip` and benchmark JSON | read file |

## 3. Live-path defects (gateway, broker, workers)

All confirmed by reading the code paths end-to-end; each now has a regression test
(`tests/test_gateway_components.py`).

1. **Routers never saw a healthy worker.** `routing/static_router.get_healthy_queues` matched only
   worker ids containing `small`/`large` and status `active`, while the pool manager registers
   `worker-<pool>-<uuid>` with status `healthy`. Every routing decision fell through to a default.
2. **Heartbeats failed to publish.** `json.dumps(hb.model_dump())` raised on `datetime` fields.
3. **Queue depth used `XLEN`**, which counts every entry ever appended to a stream. Least-loaded
   compared lifetime totals, and backpressure (`depth >= 1000`) rejected every request with 503
   after 1,000 requests in total.
4. **The pool manager started zero workers**, so without a scaling command every request timed out.
5. `routing/rl_router.py` hard-coded exploration epsilon 0.1 in the serving path.
6. ~~Trace context was injected into Redis payloads but never extracted by consumers.~~ **Corrected in
   Phase 2:** this finding was wrong. `workers/worker_pool_manager.py` does extract it; the carrier was
   corrupted by JSON decoding of `x-b3-sampled` and is now passed as strings. End-to-end continuity
   is still unverified live (see [architecture/observability.md](architecture/observability.md)).

## 4. Reproducibility defects

* Environments used the global `random` module rather than `self.np_random`, so `reset(seed=...)`
  did not make episodes reproducible.
* No separation of training / evaluation / workload / failure seeds; no scenario definitions.
* `rl/train.py` and `rl/train_capacity.py` wrote directly to `models/ppo_v2.zip` /
  `models/ppo_capacity_v1.zip`, so running training **overwrote the pretrained checkpoints**.
* `rl/pipeline.py`'s `__main__` copied the active model to the candidate path and then "promoted" it:
  the regression gate compared a model with itself.

## 5. Training/serving and policy-behaviour findings

* **Routing PPO is near-constant.** On 20,000 uniformly random valid observations `ppo_v2` picks the
  GPU pool 19,796 times (99.0 %). In the training env each step is one request and queues never
  build, so always-GPU is close to optimal there (mean reward about -265 vs about -5,008 for
  least-loaded/always-CPU, which tie-break to CPU and suffer 20 % failure-storm episodes). The policy
  is behaving correctly for the environment it was trained in. That environment does not contain
  the congestion the README describes.
* **Capacity PPO saturates.** In the new simulator `ppo_capacity_v1` terminates the GPU worker and
  spawns CPU and quantized workers up to the pool maximum (18-24 spawns per 600 s episode).
* **Feature skew.** The capacity env defines utilisation as `queue / (active * 50)` and its cache
  feature as "has an active worker"; the live `rl/capacity_feature_extractor.py` uses
  `active_requests / max_concurrency`. The live autoscaler therefore feeds the policy inputs from a
  different distribution than it was trained on. The routing observation in the env and in
  `rl/feature_extractor.py` match (now asserted by `tests/test_policies.py`).
  *Phase 2:* `rl/capacity_feature_extractor.py` now builds the observation with the training
  definition (`routing.policy_core.capacity_observation`), asserted by
  `tests/test_gateway_components.py::test_live_capacity_features_match_training_definition`. This is a code and unit-test fix only; it has not been verified against a
  running autoscaler, Redis and worker manager.

## 6. Unsupported performance claims

The committed results files are not measurements:

* `benchmarks/results/ppo_v2_run.json` and `least_loaded_v1_run.json` are semantically identical to
  the output of `benchmarks/simulate_telemetry.py` (verified by regenerating them in a scratch
  directory and comparing the JSON). That script hard-codes a warm-hit ratio around 0.85 for PPO and
  0.28 for least-loaded and derives latency from those constants.
* `benchmarks/results/verification_report.md` ("PRODUCTION READY", 76.6 % latency reduction, "All 8
  core tests passed") is produced by `benchmarks/verify_platform.py` from those files, with the
  checklist lines hard-coded.
* README claims (42 % p95 reduction, 89 % cache hit ratio vs 34 %), the `benchmark_report.md` tables
  (3,400 / 2,150 / 480 ms; 12 / 34 / 89 % warm hit; threshold-vs-PPO capacity table), "Zipf s=1.2
  across 10 model IDs" (the code uses 4 models with fixed probabilities), the "oscillation storm"
  story and "anticipatory pre-warming" have no supporting experiment, data or code path in the
  repository. `benchmarks/evaluate_temporal.py` reported the configured arrival rate as
  "throughput", computed p95 from the last batch only, and used a mock cost.
* Images in `docs/images/` were generated from the synthetic files above (see
  `benchmarks/visualize_results.py`, `benchmarks/generate_dashboard.py`). The live demo recording
  `docs/images/platform_demo.webp` was not re-verified.

The historical files are **kept unchanged** for provenance and labelled in
`benchmarks/results/LEGACY.md`; the scripts that produced them now refuse to run without `--legacy`.
