# Experiment methodology

How the simulated results in `benchmark_report.md` are produced, and what they can and cannot
support. Diagrams: [architecture/experiment_pipeline.md](architecture/experiment_pipeline.md).

## 1. Question

> On identical, seeded workloads with realistic provisioning delays and worker failures, do the
> frozen PPO checkpoints in this repository (routing `ppo_v2`, capacity `ppo_capacity_v1`) give a
> better latency / reliability / cost trade-off than standard heuristics? And within the
> hierarchical system, which layer is responsible for the difference?

The policies are evaluated **as shipped**. Nothing was retrained (see section 8).

## 2. Simulator (`cluster-sim-v1`, `rl/cluster_sim.py`)

* 1 s control ticks; requests are simulated individually with continuous arrival and service times.
* Three pools (cpu, gpu, quantized). Each worker has a fixed number of concurrency slots, an LRU
  model cache bounded by memory, and per-request service time
  `base_service_s + complexity * complexity_service_s (+ model load time on a cache miss)`.
* One FIFO queue per pool, bounded at 1,000 (mirrors one Redis stream + consumer group per pool).
  A request that cannot start within the 5 s timeout, or would finish after it, times out.
* Lifecycle and costs: [architecture/worker_lifecycle.md](architecture/worker_lifecycle.md).
  Reference values (30 s provisioning, 15 s warming, 30 s spawn cooldown, max 10 workers per pool,
  heartbeat 5 s / timeout 15 s) are taken from the original code; their provenance is documented
  at the top of `configs/scenarios/_base.yaml`.
* Routers only see workers with a fresh heartbeat. If the chosen pool has none, the request is
  re-routed to a random eligible pool and counted in `router_fallbacks`.
* Costs are **modeled cost units (CU)** per worker-second plus 1 CU per spawn. They are relative
  prices from the training environments, not cloud billing. Utilisation is modeled slot and cache
  occupancy, not hardware counters.

Validity limits: no network latency, no batching, no real model execution, perfectly reliable
Redis, no heterogeneity within a pool. Results describe this model of the system, not a deployment.

## 3. Scenario families (`configs/scenarios/`)

| family | file | workload | lifecycle / failures |
|---|---|---|---|
| normal, non-stationary | `normal_nonstationary.yaml` | 30 req/s base, sinusoid +-35 % (300 s period), ramp to 1.5x between 200-450 s, popularity shift to heavier models at 300 s | reference |
| traffic bursts | `traffic_burst.yaml` | 25 req/s base; 4x 15 s spike at 120 s, 3x 90 s sustained burst at 220 s, 0.3x drop at 340 s, three 3.5x 12 s bursts from 420 s | reference |
| worker failures | `worker_failures.yaml` | 35 req/s, sinusoid +-20 % | crash cpu at 150 s, 45 s stall quantized at 220 s, whole GPU pool at 300 s, crash cpu at 420 s, half of quantized at 480 s; background crashes 6 per worker-hour; 10 % provisioning failures; 1 % request errors; restart after 20 s |
| delayed provisioning | `delayed_provisioning.yaml` | 25 req/s, ramp to 2.2x between 100-250 s, then 1.6x for 60 s from 380 s | provisioning log-normal (median 75 s, sigma 0.5), warming 30 s, 20 % provisioning failures, 180 s timeout |

Each episode is 600 s, plus 30 s of drain with no arrivals. Metrics use the window W = [60 s, 600 s).
`reference_lifecycle.yaml` (low base load, 5x burst) is used by the smoke run and the regression gate.

## 4. Seeds and pairing

* 20 evaluation seeds (0-19) per scenario. Every seed derives four independent streams with
  `SeedSequence([seed, hash(scenario), stream])`: workload, failures, provisioning and policy.
* For each `(scenario, seed)` the **trace is generated once** and replayed for all nine strategies.
  The aggregation step verifies that every strategy saw the same trace hash.
* Provisioning outcomes use common random numbers: the k-th spawn in a pool receives the k-th
  pre-drawn delay or failure, whichever strategy requests it.
* Determinism is tested: the same seed gives bit-identical traces and metrics; different seeds do
  not (`tests/test_determinism.py`).

## 5. Strategies

| strategy | router | capacity | group |
|---|---|---|---|
| `random_static` | uniform random over healthy pools | static (1 worker per pool) | routing |
| `round_robin_static` | round robin | static | routing |
| `least_loaded_static` | min queue depth, then utilisation | static | routing |
| `cache_aware_static` | among pools with the model warm and outstanding work per slot < 1.0, the least loaded; otherwise the least-outstanding pool | static | routing |
| `ppo_static` | `ppo_v2` | static | routing |
| `ll_threshold` | least loaded | threshold: spawn at utilisation >= 0.8 for 10 s, terminate at <= 0.3 for 60 s, min 1 | ablation |
| `ppo_threshold` | `ppo_v2` | threshold | ablation |
| `ll_ppo_capacity` | least loaded | `ppo_capacity_v1` | ablation |
| `hierarchical_ppo` | `ppo_v2` | `ppo_capacity_v1` | ablation |

The four ablation strategies form a 2x2 design (router x capacity controller), which separates the
contribution of each learned layer. Static capacity isolates the routing rule.

## 6. Metrics

Definitions, units and the preferred direction for every metric are in
`evaluation/metrics.METRIC_DEFINITIONS`, which is reproduced in the README. Two rules matter for
reading the results:

* **Latency percentiles cover successful requests only.** A strategy that times out the hardest
  requests can show a low p95. Read latency together with `success_rate` and `timeout_rate`. With a
  5 s timeout, p95/p99 values near 5 s mean the tail is limited by the timeout.
* Throughput is **measured**: successful completions inside W per second. It is never the
  configured arrival rate.

## 7. Statistics (`evaluation/stats.py`)

* Per strategy: mean, SD, median, IQR and a 95 % percentile-bootstrap CI over seeds (10,000 resamples).
* Paired comparisons (A vs B on the same seeds): mean difference with a paired-bootstrap 95 % CI; a
  two-sided sign-flip permutation test (exact for n <= 16, 20,000 Monte Carlo sign flips for n = 20);
  Holm correction across all comparisons of the same metric; Cohen's d_z; matched-pairs
  rank-biserial correlation; win counts.
* Verdict `A better` / `B better` only when the CI excludes 0 **and** the Holm-adjusted p < 0.05;
  otherwise `no clear difference`.
* Seeds are the unit of replication. Requests within an episode are not independent, so no test
  treats them as samples.
* Pareto front of mean cost vs mean p95 per scenario.

The very large d_z values for some comparisons (e.g. > 30) arise because pairing removes almost all
workload variance. They show that the difference is consistent, not that it is large in absolute
terms; use the mean difference and its CI for magnitude.

## 8. Checkpoints and their limits

* Hashes are recorded in every manifest and report. Training seeds are **not recorded** for any
  shipped checkpoint, so training variance cannot be estimated. Each result is a single trained
  policy per layer, not a distribution over training runs.
* `ppo_v2` was trained in a one-request-per-step environment where queues never build. It is
  evaluated here out of distribution, under congestion. `ppo_capacity_v1` was trained in an
  aggregate environment whose utilisation feature differs from the simulator's (see the audit).
* Sections 1-7 and the main experiment evaluate the shipped checkpoints only.
* **Phase 2 retraining** (`rl/train_sim.py`, `rl/sim_env.py`) trained three routing candidates (seeds
  11-13) and two capacity candidates (seeds 21-22) in `cluster-sim-v1`, each with a seed and sha256
  sidecar. Seed protocol: candidates selected on validation seeds 1000-1009
  (`configs/experiments/candidates_validation_partial.yaml`; the pre-registered
  `candidates_validation.yaml` is kept unchanged and names checkpoints that were never trained), a
  four-way ablation on fresh test seeds 2000-2019, and the regression gate on seeds 3000-3009.
  **Both selected candidates were rejected.** The capacity critics did not converge (explained
  variance about 0). Capacity seed 23 and the control in the original capacity environment (seeds
  31-33) were not completed, so "training budget or environment" is unanswered. The routing
  candidate trades cost for tail latency. No result demonstrates hierarchical PPO control.
  Results: [../benchmark_report.md](../benchmark_report.md), section 8.
* All runs used torch 2.11.0+cpu, and no experiment was re-run under torch 2.13. `uv.lock` now pins
  torch 2.13.0. A compatibility check on Windows only (test suite; checkpoint loading; actions
  identical to torch 2.11 over 300 deterministic predictions per checkpoint with a matching
  environment) passed, and Linux CI (torch 2.13.0+cpu, Python 3.11 and 3.13) passes the test
  suite ([security.md](security.md)). The results are therefore
  torch 2.11 results. No experiment ran on the Docker stack, which was not validated.

## 9. Reproduction

```bash
uv sync --python 3.11
uv run python -m evaluation all --config configs/experiments/smoke.yaml   # 36 episodes, ~1 min
uv run python -m evaluation all --config configs/experiments/main.yaml    # 720 episodes, ~7 min on 6 processes
```

Re-running reuses cached episodes whose identity key matches (code fingerprint, scenario hash, seed,
strategy, checkpoint hashes, package versions); a changed input invalidates only the affected
episodes. `--seeds N` overrides the seed count; `--workers N` the process count.
