# Benchmark report

> **All numbers below are simulated** (`cluster-sim-v1`, 1 s ticks, request-level queues). Costs are
> modeled cost units (CU), not cloud billing; utilisation is modeled. No live Docker measurement
> was taken for this report. Generated from
> `benchmarks/results/aggregated/main/` (720/720 episodes, 0 errors, paired-trace check ok,
> raw-records sha256 `d4d9e13ead89586e`, code fingerprint `72d079644d021a59`). Method:
> [docs/experiment_methodology.md](docs/experiment_methodology.md). Full auto-generated report with 18 figures:
> [benchmarks/results/reports/main/report.md](benchmarks/results/reports/main/report.md).
>
> **Phase 2 (retrained candidates) is in [section 8](#8-phase-2-retrained-candidates).** Sections 1-7
> describe the original pretrained checkpoints and are unchanged.
>
> **Runtime versions.** Every result in this report was produced with torch 2.11.0+cpu, and none was
> re-run under torch 2.13. `uv.lock` now pins torch 2.13.0 (security update). A compatibility check under
> torch 2.13 **on Windows only** passed (test suite, checkpoint loading, prediction equality with
> torch 2.11); Linux CI has not run. See [section 8.7](#87-dependency-runtime-torch-213-compatibility-check)
> and [docs/security.md](docs/security.md).
>
> The previous version of this file reported results (42 % p95 reduction, 89 % vs 34 % warm-hit
> ratio, 3,400 / 2,150 / 480 ms tables) that came from hand-written formulas in
> `benchmarks/simulate_telemetry.py`, not from an experiment. They are withdrawn; see
> [docs/implementation_audit.md](docs/implementation_audit.md) section 6.

## 1. Setup in one paragraph

Four scenario families (normal non-stationary, traffic bursts, worker failures, delayed
provisioning) x 20 evaluation seeds x 9 strategies. For each (scenario, seed) one trace is generated
and replayed for every strategy. The 30 s provisioning and 15 s warming lifecycle is the baseline;
the delayed-provisioning family uses log-normal provisioning (median 75 s). Policies are the frozen
checkpoints `models/ppo_v2.zip` (routing, sha256 `472df9cbbcd8bec1`) and
`models/ppo_capacity_v1.zip` (capacity, sha256 `96da3cc6118d320e`); their training seeds are not
recorded. Metrics cover the window [60 s, 600 s). Latency percentiles cover **successful requests only**,
so always read them next to the success rate.

## 2. Findings

1. **PPO routing (`ppo_v2`) does not beat the simple load-aware heuristics.** With fixed capacity it
   sends ~100 % of requests to the single GPU worker (`share_gpu` = 1.00 in three families; 0.91 under
   worker failures, where the GPU pool is crashed for part of the episode). Compared with
   least-loaded and cache-aware routing, its p95 is higher and its success rate lower in **all four**
   families (all Holm-adjusted p < 0.05). Success rate is lower by 1.3 to 67 percentage points. It
   beats random and round-robin on success rate only in `normal_nonstationary` and `worker_failures`.
   This matches the audit: the checkpoint learned "always GPU" in a training environment where
   queues never form.
2. **Cache-aware routing is the best routing-only strategy.** At equal cost it has the lowest p95 of
   the static strategies in three of four families (0.97 s vs 3.16 s for least-loaded under normal
   traffic) with a similar success rate (96.6 % vs 96.8 %). Under bursts every static topology is
   overloaded: even least-loaded and cache-aware reach only 83-84 % success.
3. **The PPO capacity policy buys latency with cost.** `ll_ppo_capacity` vs the threshold autoscaler
   (`ll_threshold`): p95 is lower in all four families (by 0.76-2.17 s) and success rate is higher
   under bursts and failures (+3.2 / +3.3 pp). Cost is **+10 to +66 CU higher** (+7 % to +74 %) in every
   family. The policy terminates the GPU worker at t=0 and grows the CPU and quantized pools towards
   10 workers each, whatever the load (12.5-16.4 active workers on average vs 4.1-5.2 for
   threshold). This is static over-provisioning, not anticipatory pre-warming. In all 80
   `ll_ppo_capacity` episodes the first spawn and the GPU termination happen at t=0, before any
   load signal.
4. **In the hierarchical system, the routing PPO contributes nothing measurable.**
   `hierarchical_ppo` vs `ll_ppo_capacity` (same capacity policy, different router): no significant
   difference in success rate in three families. In `delayed_provisioning` the hierarchical system is
   worse (-1.0 pp). Costs are identical. Because the capacity policy removes the GPU pool, the
   routing policy's GPU choice is ineligible and the fallback re-routes the request:
   2,300-4,900 fallbacks per episode (`router_fallbacks`). The two policies were trained separately
   and are not co-adapted.
5. **Under delayed provisioning, PPO routing plus threshold scaling fails.** `ppo_threshold` reaches
   only 76.4 % success vs 96.3 % for `ll_threshold`: GPU-only routing keeps one pool saturated while
   slow, unreliable provisioning delays relief.
6. **No strategy dominates.** The cost-vs-p95 Pareto fronts contain cheap static heuristics
   (`cache_aware_static`, and `round_robin_static` under bursts), `ll_threshold` under bursts, and
   expensive PPO-capacity or PPO-routing-plus-threshold strategies. Which is preferable depends on the price of a timeout relative to a worker-second,
   and this study does not set that price.
7. **Threshold scaling oscillates under bursts** (5.65 direction reversals per episode in
   `traffic_burst`). The PPO capacity policy does not (0) because, apart from the one GPU
   termination at t=0, it never scales down.

## 3. Results per scenario

Mean [95 % bootstrap CI] over 20 seeds.

#### normal_nonstationary

| strategy | p95 latency (s) | success rate | successful req/s | cost (CU) | cost per 1k successes (CU) | mean active workers |
|---|---|---|---|---|---|---|
| `random_static` | 4.71 [4.68, 4.73] | 54.9% [54.5%, 55.3%] | 20.2 [20.0, 20.3] | 70 [70, 70] | 6.4 [6.4, 6.5] | 3.0 [3.0, 3.0] |
| `round_robin_static` | 4.62 [4.58, 4.66] | 53.5% [53.1%, 53.9%] | 19.7 [19.5, 19.8] | 70 [70, 70] | 6.6 [6.6, 6.7] | 3.0 [3.0, 3.0] |
| `least_loaded_static` | 3.16 [3.16, 3.16] | 96.8% [96.5%, 97.2%] | 35.4 [35.3, 35.5] | 70 [70, 70] | 3.7 [3.7, 3.7] | 3.0 [3.0, 3.0] |
| `cache_aware_static` | 0.97 [0.85, 1.11] | 96.6% [96.3%, 96.9%] | 35.3 [35.2, 35.4] | 70 [70, 70] | 3.7 [3.7, 3.7] | 3.0 [3.0, 3.0] |
| `ppo_static` | 4.91 [4.90, 4.92] | 74.4% [73.9%, 74.9%] | 27.1 [27.0, 27.3] | 70 [70, 70] | 4.8 [4.8, 4.8] | 3.0 [3.0, 3.0] |
| `ll_threshold` | 1.14 [1.02, 1.28] | 99.4% [99.3%, 99.5%] | 36.4 [36.3, 36.5] | 103 [99, 107] | 5.3 [5.1, 5.4] | 4.4 [4.3, 4.4] |
| `ppo_threshold` | 0.21 [0.14, 0.31] | 99.5% [99.5%, 99.5%] | 36.4 [36.3, 36.5] | 154 [143, 164] | 7.8 [7.2, 8.4] | 4.5 [4.3, 4.7] |
| `ll_ppo_capacity` | 0.38 [0.38, 0.38] | 99.5% [99.5%, 99.5%] | 36.4 [36.3, 36.5] | 157 [157, 157] | 8.0 [8.0, 8.0] | 16.4 [16.4, 16.4] |
| `hierarchical_ppo` | 0.39 [0.39, 0.40] | 99.5% [99.5%, 99.5%] | 36.4 [36.4, 36.6] | 157 [157, 157] | 8.0 [8.0, 8.0] | 16.4 [16.4, 16.4] |

#### traffic_burst

| strategy | p95 latency (s) | success rate | successful req/s | cost (CU) | cost per 1k successes (CU) | mean active workers |
|---|---|---|---|---|---|---|
| `random_static` | 4.05 [3.96, 4.14] | 66.9% [66.7%, 67.1%] | 25.6 [25.4, 25.7] | 70 [70, 70] | 5.1 [5.1, 5.1] | 3.0 [3.0, 3.0] |
| `round_robin_static` | 3.87 [3.80, 3.94] | 66.6% [66.3%, 66.8%] | 25.4 [25.3, 25.5] | 70 [70, 70] | 5.1 [5.1, 5.1] | 3.0 [3.0, 3.0] |
| `least_loaded_static` | 3.98 [3.90, 4.07] | 83.9% [83.4%, 84.3%] | 32.0 [31.8, 32.2] | 70 [70, 70] | 4.1 [4.0, 4.1] | 3.0 [3.0, 3.0] |
| `cache_aware_static` | 3.96 [3.83, 4.07] | 83.4% [83.0%, 83.8%] | 31.8 [31.6, 32.0] | 70 [70, 70] | 4.1 [4.1, 4.1] | 3.0 [3.0, 3.0] |
| `ppo_static` | 4.29 [4.25, 4.32] | 53.6% [53.4%, 53.9%] | 20.5 [20.4, 20.6] | 70 [70, 70] | 6.3 [6.3, 6.4] | 3.0 [3.0, 3.0] |
| `ll_threshold` | 2.59 [2.49, 2.68] | 96.3% [96.0%, 96.7%] | 36.8 [36.6, 37.0] | 147 [145, 148] | 7.4 [7.3, 7.4] | 5.2 [5.2, 5.3] |
| `ppo_threshold` | 0.44 [0.35, 0.55] | 94.2% [93.8%, 94.8%] | 36.0 [35.8, 36.2] | 160 [155, 165] | 8.2 [8.0, 8.5] | 4.4 [4.4, 4.5] |
| `ll_ppo_capacity` | 0.56 [0.47, 0.67] | 99.5% [99.5%, 99.5%] | 38.0 [37.9, 38.1] | 157 [157, 157] | 7.7 [7.6, 7.7] | 16.4 [16.4, 16.4] |
| `hierarchical_ppo` | 0.50 [0.40, 0.63] | 99.5% [99.4%, 99.5%] | 38.0 [37.9, 38.1] | 157 [157, 157] | 7.7 [7.6, 7.7] | 16.4 [16.4, 16.4] |

#### worker_failures

| strategy | p95 latency (s) | success rate | successful req/s | cost (CU) | cost per 1k successes (CU) | mean active workers |
|---|---|---|---|---|---|---|
| `random_static` | 4.82 [4.81, 4.84] | 65.9% [64.7%, 66.9%] | 23.4 [23.0, 23.7] | 70 [70, 70] | 5.6 [5.5, 5.7] | 2.6 [2.6, 2.6] |
| `round_robin_static` | 4.81 [4.79, 4.83] | 63.9% [63.1%, 64.9%] | 22.7 [22.4, 23.0] | 70 [70, 70] | 5.7 [5.7, 5.8] | 2.6 [2.6, 2.6] |
| `least_loaded_static` | 3.03 [2.92, 3.14] | 90.3% [88.9%, 91.5%] | 32.1 [31.6, 32.5] | 70 [70, 70] | 4.1 [4.0, 4.1] | 2.6 [2.6, 2.6] |
| `cache_aware_static` | 1.40 [0.99, 1.84] | 90.4% [89.1%, 91.6%] | 32.1 [31.6, 32.5] | 70 [70, 70] | 4.1 [4.0, 4.1] | 2.6 [2.6, 2.6] |
| `ppo_static` | 3.51 [3.23, 3.81] | 89.0% [87.3%, 90.5%] | 31.6 [31.1, 32.2] | 70 [70, 70] | 4.1 [4.0, 4.2] | 2.6 [2.6, 2.6] |
| `ll_threshold` | 2.20 [1.86, 2.51] | 95.4% [94.3%, 96.4%] | 33.9 [33.5, 34.3] | 90 [87, 93] | 4.9 [4.7, 5.1] | 4.1 [3.9, 4.3] |
| `ppo_threshold` | 0.84 [0.36, 1.42] | 93.3% [92.7%, 94.0%] | 33.1 [32.9, 33.4] | 180 [171, 187] | 10.0 [9.6, 10.4] | 4.5 [4.3, 4.6] |
| `ll_ppo_capacity` | 0.41 [0.39, 0.44] | 98.7% [98.5%, 98.9%] | 35.1 [35.0, 35.3] | 156 [155, 157] | 8.2 [8.2, 8.3] | 15.5 [15.3, 15.6] |
| `hierarchical_ppo` | 0.48 [0.39, 0.60] | 98.6% [98.4%, 98.8%] | 35.1 [34.9, 35.3] | 156 [155, 157] | 8.2 [8.2, 8.3] | 15.5 [15.3, 15.6] |

#### delayed_provisioning

| strategy | p95 latency (s) | success rate | successful req/s | cost (CU) | cost per 1k successes (CU) | mean active workers |
|---|---|---|---|---|---|---|
| `random_static` | 4.89 [4.89, 4.90] | 49.0% [48.5%, 49.4%] | 25.6 [25.3, 25.8] | 70 [70, 70] | 5.1 [5.0, 5.1] | 3.0 [3.0, 3.0] |
| `round_robin_static` | 4.87 [4.86, 4.88] | 46.9% [46.4%, 47.3%] | 24.5 [24.3, 24.7] | 70 [70, 70] | 5.3 [5.3, 5.4] | 3.0 [3.0, 3.0] |
| `least_loaded_static` | 3.22 [3.20, 3.24] | 90.6% [90.4%, 90.8%] | 47.4 [47.2, 47.5] | 70 [70, 70] | 2.7 [2.7, 2.8] | 3.0 [3.0, 3.0] |
| `cache_aware_static` | 1.94 [1.91, 1.96] | 90.9% [90.7%, 91.0%] | 47.5 [47.4, 47.6] | 70 [70, 70] | 2.7 [2.7, 2.7] | 3.0 [3.0, 3.0] |
| `ppo_static` | 4.99 [4.99, 4.99] | 23.8% [23.5%, 24.1%] | 12.4 [12.3, 12.6] | 70 [70, 70] | 10.5 [10.4, 10.6] | 3.0 [3.0, 3.0] |
| `ll_threshold` | 2.86 [2.53, 3.13] | 96.3% [95.1%, 97.4%] | 50.4 [49.7, 51.0] | 116 [111, 121] | 4.2 [4.1, 4.4] | 4.2 [4.1, 4.3] |
| `ppo_threshold` | 3.59 [2.99, 4.18] | 76.4% [67.6%, 84.8%] | 40.0 [35.3, 44.3] | 143 [138, 149] | 7.1 [6.3, 7.9] | 3.8 [3.6, 3.9] |
| `ll_ppo_capacity` | 0.69 [0.41, 1.13] | 97.8% [96.0%, 98.9%] | 51.2 [50.3, 51.8] | 156 [155, 158] | 5.7 [5.6, 5.7] | 12.5 [12.1, 13.0] |
| `hierarchical_ppo` | 0.74 [0.39, 1.23] | 96.7% [94.7%, 98.0%] | 50.7 [49.6, 51.4] | 156 [155, 158] | 5.7 [5.6, 5.8] | 12.5 [12.1, 13.0] |

## 4. Paired comparisons

Each cell: mean difference A - B [95 % paired-bootstrap CI], Holm-adjusted permutation p, number of
seeds with A > B / A < B, and the significantly better side (**A**, **B**, or n.s.). For latency
and cost lower is better; for success rate higher is better.


#### p95 latency (s): difference A - B, 95% paired-bootstrap CI, Holm-adjusted p, seeds with A>B / A<B (of 20); bold = significantly better side

| A vs B | normal_nonstationary | traffic_burst | worker_failures | delayed_provisioning |
|---|---|---|---|---|
| `ppo_static` vs `least_loaded_static` | +1.75 [+1.73, +1.76] p=<0.001 20/0 **B** | +0.30 [+0.23, +0.38] p=<0.001 20/0 **B** | +0.48 [+0.19, +0.79] p=0.047 14/6 **B** | +1.77 [+1.75, +1.79] p=<0.001 20/0 **B** |
| `ppo_static` vs `cache_aware_static` | +3.93 [+3.79, +4.06] p=<0.001 20/0 **B** | +0.33 [+0.21, +0.45] p=<0.001 19/1 **B** | +2.11 [+1.66, +2.53] p=<0.001 19/1 **B** | +3.05 [+3.03, +3.08] p=<0.001 20/0 **B** |
| `ppo_static` vs `round_robin_static` | +0.29 [+0.24, +0.33] p=<0.001 20/0 **B** | +0.42 [+0.34, +0.50] p=<0.001 19/1 **B** | -1.30 [-1.60, -0.99] p=<0.001 0/20 **A** | +0.12 [+0.11, +0.13] p=<0.001 20/0 **B** |
| `ppo_static` vs `random_static` | +0.20 [+0.18, +0.23] p=<0.001 20/0 **B** | +0.23 [+0.15, +0.32] p=<0.001 19/1 **B** | -1.32 [-1.60, -1.01] p=<0.001 0/20 **A** | +0.10 [+0.09, +0.10] p=<0.001 20/0 **B** |
| `hierarchical_ppo` vs `ll_threshold` | -0.75 [-0.89, -0.63] p=<0.001 0/20 **A** | -2.09 [-2.22, -1.96] p=<0.001 0/20 **A** | -1.72 [-2.04, -1.38] p=<0.001 0/20 **A** | -2.12 [-2.55, -1.60] p=<0.001 2/18 **A** |
| `ppo_threshold` vs `ll_threshold` | -0.93 [-1.10, -0.76] p=<0.001 1/19 **A** | -2.15 [-2.30, -1.98] p=<0.001 0/20 **A** | -1.36 [-2.01, -0.60] p=0.026 4/16 **A** | +0.73 [+0.14, +1.30] p=0.168 13/7 n.s. |
| `ll_ppo_capacity` vs `ll_threshold` | -0.76 [-0.89, -0.64] p=<0.001 0/20 **A** | -2.03 [-2.15, -1.89] p=<0.001 0/20 **A** | -1.78 [-2.10, -1.44] p=<0.001 0/20 **A** | -2.17 [-2.58, -1.66] p=<0.001 1/19 **A** |
| `hierarchical_ppo` vs `ppo_threshold` | +0.18 [+0.08, +0.25] p=0.018 18/2 **B** | +0.06 [-0.09, +0.22] p=1.000 14/6 n.s. | -0.36 [-0.97, +0.15] p=1.000 14/6 n.s. | -2.84 [-3.55, -2.05] p=<0.001 1/19 **A** |
| `hierarchical_ppo` vs `ll_ppo_capacity` | +0.01 [+0.00, +0.02] p=<0.001 19/1 **B** | -0.07 [-0.22, +0.11] p=1.000 5/15 n.s. | +0.07 [-0.02, +0.19] p=1.000 17/3 n.s. | +0.06 [-0.20, +0.43] p=1.000 13/7 n.s. |

#### success rate (pp): difference A - B, 95% paired-bootstrap CI, Holm-adjusted p, seeds with A>B / A<B (of 20); bold = significantly better side

| A vs B | normal_nonstationary | traffic_burst | worker_failures | delayed_provisioning |
|---|---|---|---|---|
| `ppo_static` vs `least_loaded_static` | -22.4 [-22.9, -21.9] p=<0.001 0/20 **B** | -30.2 [-30.7, -29.8] p=<0.001 0/20 **B** | -1.3 [-1.8, -0.9] p=<0.001 0/20 **B** | -66.8 [-67.2, -66.5] p=<0.001 0/20 **B** |
| `ppo_static` vs `cache_aware_static` | -22.2 [-22.7, -21.6] p=<0.001 0/20 **B** | -29.7 [-30.1, -29.4] p=<0.001 0/20 **B** | -1.5 [-2.1, -1.0] p=<0.001 0/20 **B** | -67.1 [-67.4, -66.7] p=<0.001 0/20 **B** |
| `ppo_static` vs `round_robin_static` | +20.9 [+20.2, +21.6] p=<0.001 20/0 **A** | -12.9 [-13.2, -12.7] p=<0.001 0/20 **B** | +25.1 [+23.8, +26.2] p=<0.001 20/0 **A** | -23.1 [-23.6, -22.6] p=<0.001 0/20 **B** |
| `ppo_static` vs `random_static` | +19.5 [+18.9, +20.2] p=<0.001 20/0 **A** | -13.3 [-13.5, -13.1] p=<0.001 0/20 **B** | +23.1 [+22.2, +24.1] p=<0.001 20/0 **A** | -25.2 [-25.6, -24.7] p=<0.001 0/20 **B** |
| `hierarchical_ppo` vs `ll_threshold` | +0.1 [+0.0, +0.1] p=0.189 13/4 n.s. | +3.1 [+2.8, +3.4] p=<0.001 20/0 **A** | +3.2 [+2.3, +4.3] p=<0.001 20/0 **A** | +0.4 [-1.2, +1.9] p=0.608 11/9 n.s. |
| `ppo_threshold` vs `ll_threshold` | +0.1 [+0.0, +0.2] p=<0.001 16/0 **A** | -2.2 [-2.5, -1.7] p=<0.001 1/19 **B** | -2.1 [-3.3, -0.8] p=0.046 4/16 **B** | -19.9 [-28.7, -11.4] p=0.001 2/18 **B** |
| `ll_ppo_capacity` vs `ll_threshold` | +0.1 [+0.0, +0.2] p=<0.001 16/0 **A** | +3.2 [+2.8, +3.5] p=<0.001 20/0 **A** | +3.3 [+2.3, +4.4] p=<0.001 20/0 **A** | +1.5 [-0.0, +2.8] p=0.257 14/6 n.s. |
| `hierarchical_ppo` vs `ppo_threshold` | -0.0 [-0.0, -0.0] p=0.103 0/7 n.s. | +5.3 [+4.7, +5.6] p=<0.001 19/0 **A** | +5.4 [+4.5, +6.0] p=<0.001 19/1 **A** | +20.3 [+11.4, +29.5] p=0.003 18/2 **A** |
| `hierarchical_ppo` vs `ll_ppo_capacity` | -0.0 [-0.0, -0.0] p=0.103 0/7 n.s. | -0.0 [-0.1, +0.0] p=0.374 5/6 n.s. | -0.1 [-0.2, +0.0] p=0.374 5/14 n.s. | -1.0 [-1.5, -0.6] p=<0.001 2/18 **B** |

#### cost (CU): difference A - B, 95% paired-bootstrap CI, Holm-adjusted p, seeds with A>B / A<B (of 20); bold = significantly better side

| A vs B | normal_nonstationary | traffic_burst | worker_failures | delayed_provisioning |
|---|---|---|---|---|
| `hierarchical_ppo` vs `ll_threshold` | +53.9 [+50.3, +57.8] p=<0.001 20/0 **B** | +10.4 [+9.4, +11.8] p=<0.001 20/0 **B** | +66.1 [+62.8, +68.9] p=<0.001 20/0 **B** | +40.9 [+35.3, +45.9] p=<0.001 20/0 **B** |
| `ppo_threshold` vs `ll_threshold` | +50.4 [+37.6, +62.9] p=<0.001 20/0 **B** | +12.8 [+8.2, +18.4] p=<0.001 20/0 **B** | +90.2 [+81.2, +98.3] p=<0.001 20/0 **B** | +27.9 [+22.2, +33.8] p=<0.001 20/0 **B** |
| `ll_ppo_capacity` vs `ll_threshold` | +53.9 [+50.3, +57.8] p=<0.001 20/0 **B** | +10.4 [+9.4, +11.8] p=<0.001 20/0 **B** | +66.1 [+62.8, +68.9] p=<0.001 20/0 **B** | +40.9 [+35.3, +45.9] p=<0.001 20/0 **B** |
| `hierarchical_ppo` vs `ppo_threshold` | +3.5 [-7.4, +14.4] p=1.000 9/11 n.s. | -2.4 [-7.7, +1.8] p=1.000 16/4 n.s. | -24.1 [-31.8, -15.1] p=0.010 2/18 **A** | +13.1 [+8.2, +18.0] p=0.005 17/3 **B** |
| `hierarchical_ppo` vs `ll_ppo_capacity` | +0.0 [+0.0, +0.0] p=1.000 0/0 n.s. | +0.0 [+0.0, +0.0] p=1.000 0/0 n.s. | -0.0 [-0.0, +0.0] p=1.000 0/2 n.s. | -0.0 [-0.0, +0.0] p=1.000 1/3 n.s. |


## 5. Figures

All figures are in `benchmarks/results/reports/main/figures/`. The most informative are:

* `pareto_cost_p95.png`: cost vs p95 per scenario, with the Pareto front.
* `latency.png`: p50 / p95 / p99 with CIs for every strategy and scenario.
* `success_rate.png`, `throughput.png`, `cost_total.png`, `scaling.png`.
* `timeseries_<scenario>.png`: offered load, backlog, active workers and successful completions over time (mean over 20 seeds, 5 s bins).

![Cost vs p95](benchmarks/results/reports/main/figures/pareto_cost_p95.png)

## 6. Threats to validity

* **Single checkpoint per layer, unknown training seeds.** No training-variance estimate is possible.
  The conclusions concern these two checkpoints, not PPO as a method.
* **Out-of-distribution evaluation.** `ppo_v2` was trained without congestion, and `ppo_capacity_v1`
  on a different utilisation feature. Retraining in `cluster-sim-v1` could change findings 1, 3 and 4.
* **Simulator fidelity.** No network, batching, real inference or Redis effects. Costs and
  utilisation are modeled. The relative ordering of strategies is the robust output; absolute values are not.
* **Success-conditioned latency.** Strategies that time out many requests can show a lower p95.
  Success rate, timeout rate and throughput are reported for that reason.
* **Warm-up exclusion favours the PPO capacity policy.** It terminates the only GPU worker at t=0,
  and during the first 60 s (excluded from all metrics) its backlog peaks at about 200 requests and
  completions collapse (`timeseries_worker_failures.png`). A deployment would see this transient on
  every restart of the controller.
* **Effect sizes.** Pairing removes most workload variance, so Cohen's d_z can be very large for small
  absolute differences. Use the mean differences above for magnitude.

## 7. Reproduce

```bash
uv sync --python 3.11
uv run python -m evaluation all --config configs/experiments/main.yaml
```

Outputs: raw `benchmarks/results/raw/main/episodes.jsonl` (not tracked in Git: regenerated by the
command above; its sha256 is in the tracked `manifest.json`) + `manifest.json`; aggregated
`benchmarks/results/aggregated/main/{episodes,summary,comparisons,pareto}.csv` + `summary.json`;
report `benchmarks/results/reports/main/`.

## 8. Phase 2: retrained candidates

**What kind of evidence each part is.** 8.1 is training telemetry. 8.2 is *validation* (used to
select candidates, with one disclosed exploratory look). 8.3 is the *fresh test* (seeds never used
before, candidates fixed in advance). 8.4 is the regression gate. Everything is **simulated**
(`cluster-sim-v1`, code fingerprint `72d079644d021a59`, unchanged from Phase 1). **No live Docker
measurement was taken in Phase 2** (section 8.6). No candidate was promoted, and the original
checkpoints are unchanged (sha256 rechecked: `ppo_v2` `472df9cb…`, `ppo_capacity_v1` `96da3cc6…`,
`ppo_v1` `3c897eec…`). Why the originals fail and what the retraining changes:
[docs/ppo_investigation.md](docs/ppo_investigation.md).

### 8.1 Candidates that exist (and those that do not)

Trained with `python -m rl.train_sim` on randomized training scenarios
(`rl.sim_env.sample_training_scenario`, disjoint from the four evaluation families), 8 parallel
environments, torch 2.11.0+cpu, SB3 2.8.0, gymnasium 1.2.3, numpy 2.4.4. Every checkpoint's sha256
matches its `.meta.json` sidecar. Full record:
`benchmarks/results/reports/phase2/candidate_training.json`.

| candidate | sha256 | steps | entropy first -> last | explained variance (last / max) | wall |
|---|---|---|---|---|---|
| `routing_sim_s11` | `3f239d5bc9ca6321` | 303,104 | 1.089 -> 0.606 nats | 0.856 / 0.991 | 260 s |
| `routing_sim_s12` | `50eb8f949c565e25` | 303,104 | 1.088 -> 0.571 | 0.881 / 0.978 | 247 s |
| `routing_sim_s13` | `576bbeb52546914e` | 303,104 | 1.089 -> 0.547 | 0.935 / 0.935 | 370 s |
| `capacity_sim_s21` | `4024f116e0d40646` | 100,352 | 3.295 -> 2.695 | **0.000 / 0.008** | 1,171 s |
| `capacity_sim_s22` | `0fe84fb3d4ba8a97` | 100,352 | 3.295 -> 2.950 | **0.000 / 0.010** | 971 s |
| `capacity_sim_s23` | **missing** | | | | |
| `capacity_v1env_s31..s33` (budget control in the original env) | **missing** | | | | |

* **Only two capacity candidates exist.** Training was stopped twice by the host's memory-pressure
  protection; s23 and the budget-control seeds 31-33 were never produced, so the question "budget
  or environment?" from the investigation is **not answered**.
* **The capacity critics never learned** (explained variance about 0 for both seeds, from the
  first update to the last). Mean episode return still improved (s21: -1,016 -> -385), but the
  policies are far from converged: entropy stayed near its maximum (3.30 nats for three 3-way heads).
* Routing `ep_rew_mean` falls during training only because training episodes got longer (the
  random scenarios are not comparable to each other); the critic explains 86-94 % of return variance.

### 8.2 Validation (selection) on seeds 1000-1009

`configs/experiments/candidates_validation_partial.yaml` (4 families x 10 seeds x 8 strategies =
320 episodes, raw sha256 `58309acde507f57a`). It is the pre-registered
`candidates_validation.yaml` (left unchanged) without the missing checkpoints. Selection rule
unchanged: capacity = lowest mean `J = cost + 0.05 x lost requests`; routing = highest mean success
rate (0.1 pp ties -> p95). Applied by `python -m evaluation.select_candidates`
(`aggregated/candidates_validation_partial/selection.json`).

**Disclosure:** one exploratory look preceded this run: `routing_sim_s11` with the threshold
scaler on `traffic_burst` and `normal_nonstationary`, **seed 1000** (inside the validation range).
No other candidate and no other validation seed had been evaluated. Also, the first version of the
selector ranked the original checkpoints alongside the candidates; this contradicted the
pre-registered "one candidate per kind" and was fixed (originals are reported, not selectable)
before the selection was recorded. With the buggy version the original capacity policy would have
"won"; no threshold was changed.

Means over all 40 episodes per strategy:

| strategy | p95 s | p99 s | success | timeout | succ. rps | cost CU | util | workers mean / max | slots | backlog p95 | fallbacks | J |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LL + threshold (baseline) | 1.755 | 3.626 | 0.974 | 0.020 | 39.71 | 115.0 | 0.42 | 4.5 / 7.2 | 27 | 73.0 | 0 | 142.4 |
| original PPO routing + threshold | 1.022 | 2.613 | 0.936 | 0.058 | 37.95 | 158.2 | 0.18 | 4.3 / 5.2 | 23 | 112.2 | 54 | 233.0 |
| s11 routing + threshold | 0.335 | 0.962 | 0.979 | 0.015 | 39.96 | 148.3 | 0.20 | 4.1 / 5.0 | 22 | 41.4 | 210 | 169.0 |
| s12 routing + threshold | 0.529 | 1.660 | 0.977 | 0.017 | 39.89 | 155.4 | 0.19 | 4.2 / 5.1 | 23 | 42.3 | 203 | 178.0 |
| **s13 routing + threshold (selected)** | 0.389 | 1.540 | **0.980** | 0.013 | 39.99 | 152.5 | 0.19 | 4.2 / 5.0 | 22 | 30.3 | 182 | 172.2 |
| LL + original PPO capacity | 0.517 | 2.097 | 0.989 | 0.004 | 40.34 | 156.9 | 0.10 | 15.2 / 19.9 | 106 | 12.8 | 0 | 168.8 |
| LL + s21 capacity | 0.380 | 0.679 | 0.993 | 0.001 | 40.45 | 210.9 | 0.09 | 16.2 / 20.9 | 110 | 0.1 | 0 | 218.2 |
| **LL + s22 capacity (selected)** | 3.255 | 4.554 | 0.904 | 0.090 | 36.78 | 70.2 | 0.71 | 2.9 / 3.0 | 17 | 220.0 | 0 | **176.5** |

(request error rate is 0.006 for all strategies: it is the scenario's injected error probability.)

**Guardrails** (the regression gate's own limits, `rl.pipeline.Guardrails`, per scenario):

| candidate | vs active original | vs LL + threshold | why |
|---|---|---|---|
| s13 routing | FAIL | FAIL | p95 +85 % vs original in traffic_burst; cost +12 to +64 % vs LL + threshold |
| s11 routing | FAIL | FAIL | p95 +42 %, p99 +40 % vs original in worker_failures; success -2.2 pp vs baseline there |
| s12 routing | FAIL | FAIL | p95 +215 % vs original in traffic_burst; cost up to +71 % |
| s22 capacity | FAIL | FAIL | **under-provisioning**: never scales above the initial 1/1/1 workers; success -2.8 to -16 pp, p95 up to +727 % |
| s21 capacity | FAIL | FAIL | **over-provisioning**: 16 workers on average (110 slots vs 27); cost +34 % vs original, +45 to +131 % vs baseline |

**Both selected candidates are REJECTED.** s22 won the capacity objective only because it costs
almost nothing: it is a static minimal topology, not a learned scaler. s21's low latency is bought
with 4x the capacity and must not be read as an improvement.

### 8.3 Fresh test: four-way ablation on seeds 2000-2019

`configs/experiments/candidates_test_ablation.yaml`, 4 families x 20 seeds x 4 strategies = 320
episodes (raw sha256 `78b213789d81e5e4`), identical traces per (scenario, seed) for all strategies.
Seeds are disjoint from training, validation (1000-1009), Phase 1 (0-19) and regression (3000-3009).
The candidates are the ones selected in 8.2, **both rejected**; nothing was substituted. Full
auto-generated report with 18 figures:
[benchmarks/results/reports/candidates_test_ablation/report.md](benchmarks/results/reports/candidates_test_ablation/report.md).

Means over 20 seeds:

| scenario | strategy | p95 s | p99 s | success | succ. rps | cost CU | workers | backlog p95 | fallbacks |
|---|---|---|---|---|---|---|---|---|---|
| normal_nonstationary | LL + threshold | 1.108 | 3.398 | 0.993 | 36.31 | 107.6 | 4.4 | 15.0 | 0 |
| | s13 + threshold | 0.185 | 0.355 | 0.995 | 36.39 | 139.9 | 4.2 | 2.5 | 0 |
| | LL + s22 | 3.163 | 4.358 | 0.971 | 35.47 | 70.2 | 3.0 | 82.2 | 0 |
| | s13 + s22 | 0.427 | 0.476 | 0.995 | 36.37 | 70.2 | 3.0 | 13.0 | 0 |
| traffic_burst | LL + threshold | 2.609 | 3.751 | 0.965 | 36.86 | 147.1 | 5.4 | 107.2 | 0 |
| | s13 + threshold | 0.652 | 3.314 | 0.986 | 37.66 | 162.9 | 4.5 | 12.3 | 0 |
| | LL + s22 | 3.984 | 4.908 | 0.837 | 31.97 | 70.2 | 3.0 | 267.5 | 0 |
| | s13 + s22 | 1.380 | 3.318 | 0.986 | 37.66 | 70.2 | 3.0 | 74.7 | 0 |
| worker_failures | LL + threshold | 2.149 | 3.911 | 0.958 | 33.97 | 95.1 | 4.1 | 99.3 | 0 |
| | s13 + threshold | 0.322 | 2.595 | 0.956 | 33.90 | 138.8 | 3.8 | 56.8 | 739 |
| | LL + s22 | 2.952 | 4.336 | 0.907 | 32.16 | 70.2 | 2.6 | 166.6 | 0 |
| | s13 + s22 | 0.800 | 3.754 | 0.941 | 33.37 | 70.2 | 2.6 | 94.4 | 1,424 |
| delayed_provisioning | LL + threshold | 2.663 | 4.128 | 0.973 | 50.84 | 116.5 | 4.2 | 189.5 | 0 |
| | s13 + threshold | 0.400 | 0.573 | 0.995 | 51.99 | 151.4 | 3.9 | 15.8 | 0 |
| | LL + s22 | 3.246 | 4.386 | 0.908 | 47.43 | 70.2 | 3.0 | 347.6 | 0 |
| | s13 + s22 | 1.411 | 4.774 | 0.956 | 49.93 | 70.2 | 3.0 | 227.2 | 0 |

Paired differences vs LL + threshold (A - B, 95 % paired-bootstrap CI, Cohen's d_z, Holm-adjusted p
over all metrics x comparisons; full table `aggregated/candidates_test_ablation/comparisons.csv`):

| scenario | A | p95 s | success (abs) | cost CU |
|---|---|---|---|---|
| normal | s13 + threshold | -0.92 [-1.06, -0.81], d_z -3.1, p<0.001 | +0.0018 [+0.0012, +0.0025], p<0.001 | +32.2 [+21.7, +44.0], p<0.001 |
| burst | s13 + threshold | -1.96 [-2.06, -1.85], p<0.001 | +0.0213 [+0.0189, +0.0236], p<0.001 | +15.8 [+11.5, +21.0], p<0.001 |
| failures | s13 + threshold | -1.83 [-2.12, -1.52], p<0.001 | -0.0020 [-0.0080, +0.0043], p=1.0 | +43.8 [+32.7, +55.9], p<0.001 |
| delayed | s13 + threshold | -2.26 [-2.60, -1.87], p<0.001 | +0.0220 [+0.0130, +0.0318], p<0.001 | +34.9 [+29.6, +39.8], p<0.001 |
| normal | LL + s22 | +2.05 [+1.92, +2.16], p<0.001 | -0.0226 [-0.0252, -0.0197], p<0.001 | -37.4, p<0.001 |
| burst | LL + s22 | +1.37 [+1.25, +1.51], p<0.001 | -0.1279 [-0.1326, -0.1232], p<0.001 | -76.9, p<0.001 |
| failures | LL + s22 | +0.80 [+0.48, +1.14], p<0.001 | -0.0510 [-0.0657, -0.0370], p<0.001 | -24.9, p<0.001 |
| delayed | LL + s22 | +0.58 [+0.25, +0.97], p=0.002 | -0.0649 [-0.0737, -0.0552], p<0.001 | -46.3, p<0.001 |
| normal | s13 + s22 | -0.68 [-0.81, -0.57], p<0.001 | +0.0018 [+0.0012, +0.0025], p<0.001 | -37.4, p<0.001 |
| burst | s13 + s22 | -1.23 [-1.37, -1.08], p<0.001 | +0.0213 [+0.0189, +0.0236], p<0.001 | -76.9, p<0.001 |
| failures | s13 + s22 | -1.35 [-1.71, -0.98], p<0.001 | **-0.0168 [-0.0256, -0.0083], p=0.006** | -24.9, p<0.001 |
| delayed | s13 + s22 | -1.25 [-1.75, -0.65], p=0.002 | **-0.0169 [-0.0251, -0.0077], p=0.011** | -46.3, p<0.001 |

How to read this:

1. **Routing candidate s13 trades cost for tail latency; it is not an overall improvement.** p95 is
   0.9-2.3 s lower in every family. Success is significantly higher in three families (+0.18 to
   +2.2 pp) but **lower under worker failures: 95.60 % vs 95.80 % for the baseline, -0.20 pp**
   (95 % CI [-0.80, +0.43] pp, Holm p = 1.0, so not statistically distinguishable; on the
   validation seeds it was also lower, 94.97 % vs 95.28 %, -0.30 pp). The drop is
   within the gate's registered success guardrail (at most -0.5 pp), but it is not "equal or
   better". Every family costs 15.8-43.8 modeled CU (+11 to +46 %) more. With the threshold autoscaler it sends 93-100 % of requests to the GPU pool
   and never uses CPU, and the autoscaler then pays for GPU capacity (GPU cost 118-144 CU vs 63-108
   for LL). Unlike `ppo_v2` it does respond to congestion: on the fixed 1/1/1 topology (s13 + s22) it
   moves 8-26 % of traffic to the quantized pool. The cost increase exceeds the gate's +10 % limit, so
   it is not an unqualified improvement. See point 4 for fallbacks.
2. **Capacity candidate s22 is not a learned scaler.** Cost is exactly 70.2 CU in all 80 episodes:
   it never spawns a worker (max 3 = the initial topology) and does not replace crashed workers.
   Its "savings" are bought with 2-13 pp of lost success. Rejected.
3. **"PPO + PPO" is really "s13 routing on a fixed 1/1/1 topology".** It is cheaper than the
   baseline in all families, and slightly more reliable in normal and burst traffic (+0.18 and
   +2.1 pp), but loses 1.7 pp success
   (significant) under worker failures and delayed provisioning, where capacity has to be added.
   This mainly shows that the threshold autoscaler over-spends in this simulator, not that the
   hierarchy works; a static-topology baseline with s13 would be needed to claim more.
4. **Fallbacks: PPO's selected action is not always the effective destination.** In
   `cluster-sim-v1`, when the router picks a pool with no worker whose heartbeat is fresh, the
   simulator overrides it with a **uniformly random eligible pool** (CPU if none is eligible) and
   counts a fallback (`rl/cluster_sim.py::_route`). `share_*`, latency and success are measured on
   the *effective* destination; `router_fallbacks` counts the whole episode, the other metrics only
   the measurement window. For s13 the fallback count is **181.6 per episode averaged over all 40
   validation episodes**, but all of it comes from `worker_failures` (726.5 per episode there, about
   3.8 % of offered requests; 0 in the other three families). On the test seeds: 739 per episode
   with the threshold scaler and 1,424 with s22. The original `ppo_v2` has 215 in the same family.
   What the code establishes: the eligibility flag in s13's observation comes from the same
   `eligible_pools(now)` call that triggers the override, so at each fallback the policy picked a
   pool its own input marked ineligible. What is **not** established: how much of s13's
   worker-failure outcome is due to its own choices, because those requests were placed at random
   by the fallback, not by the policy. No per-decision log of chosen vs effective pool was recorded.
5. Compared with the original PPO policies (Phase 1, sections 2-4; validation table above), the
   retrained routing policy is clearly better: success 0.980 vs 0.936, p95 0.39 vs 1.02 s on
   validation. The retrained capacity policies are not better than the original; all three fail
   the guardrails in different directions (over-provisioning: original and s21; never scaling: s22).

### 8.4 Regression gate (candidate vs active, different checkpoints)

`python -m rl.pipeline --kind <k> --active <original> --candidate <candidate> --seeds 10 --seed-start 3000`
(scenarios `reference_lifecycle`, `traffic_burst`, `worker_failures`, `delayed_provisioning`; no `--promote`).

| kind | active (sha256) | candidate (sha256) | seeds | decision | failed checks | report |
|---|---|---|---|---|---|---|
| routing | `models/ppo_v2.zip` `472df9cb…2fcf` | `routing_sim_s13` `576bbeb5…6aea` | 3000-3009 | **REJECT** (exit 1) | traffic_burst p95 +99.3 %; worker_failures p99 +16.3 % | `reports/regression/regression_routing_20261216T075110Z.json` |
| capacity | `models/ppo_capacity_v1.zip` `96da3cc6…eb5e` | `capacity_sim_s22` `0fe84fb3…e60b` | 3000-3009 | **REJECT** (exit 1) | 13 checks in 4 scenarios: p95 +113 to +692 %, success -7.8 to -16.2 pp, throughput -8 to -16 % | `reports/regression/regression_capacity_20261216T075553Z.json` |

The gate loaded each checkpoint through the adapter for its observation version (v1 originals, v2
candidates) and evaluated genuinely different policies.

### 8.5 What this does and does not show

* Shown, in simulation: an observation and reward that expose congestion (sim-env v2) produce a
  routing policy that shifts load away from a saturated pool, unlike `ppo_v2` (8.3 point 1 and
  [docs/ppo_investigation.md](docs/ppo_investigation.md)).
* Not shown: a capacity policy that beats a threshold heuristic. With 2 seeds, non-learning critics
  and no budget control, the capacity results say only that 100k steps of this setup are not enough.
* Selection used validation seeds with one disclosed exploratory look at seed 1000; the test seeds
  2000-2019 were untouched until 8.3 ran.

### 8.6 Live Docker validation: **not run in Phase 2**

The image build failed three times. Builds 2 and 4 lost BuildKit's connection (EOF); build 3 timed
out downloading `grpcio`. These failures coincided with heavy CPU and memory pressure on the host.
In addition, launching Docker Desktop
auto-started containers of seven unrelated projects, so Docker was stopped and not restarted.
`docker compose config -q` passes (exit 0); nothing else about the live stack was verified in this
phase. `benchmarks/live_validation.py` (gateway, worker registration and heartbeats, per-policy
requests, burst, worker-manager stop/restart with queue draining and DLQ, Prometheus, Grafana,
Jaeger trace continuity) is ready but **has never been run**.

### 8.7 Dependency runtime: torch 2.13 compatibility check

All training, validation, test, ablation and regression runs in sections 1-8 used the local
environment with torch 2.11.0+cpu, SB3 2.8.0 and setuptools 81.0.0. **Every number in this report
comes from torch 2.11; none of these experiments was re-run under torch 2.13.** To address security
advisories (torch PYSEC-2025-194 and two setuptools advisories) `uv.lock` was updated to torch 2.13.0
and setuptools 84.2.1.

A compatibility check of that lock was run on 2026-12-16 in a separate, temporary environment
installed from `uv.lock` with `uv sync --frozen` (Windows, Python 3.11.0, torch 2.13.0+cpu, setuptools 84.2.1, SB3 2.8.0, gymnasium 1.2.3, NumPy 2.4.4):

* Test suite: 145 passed, 0 skipped, 0 failed. Ruff passed; mypy passed (15 files); `uv lock --check`
  passed.
* Checkpoints: all eight archives loaded with SB3 2.8.0 under torch 2.13. The seven with a matching
  environment (`ppo_v2`, `ppo_capacity_v1`, the five Phase 2 candidates) each made 300 deterministic
  predictions in that environment. Observation and action spaces matched the environment, every
  action was valid and every probability finite. Actions were identical to torch 2.11 on the same
  observations and to the NumPy re-implementation; action probabilities differed from torch 2.11 by
  at most 2.4e-07 (float32 rounding). `ppo_v1` has no matching environment: it deserializes and gives
  the same outputs under both versions on random in-space observations, which does not validate it as
  a policy. No checkpoint was modified or re-saved.

Not covered: Linux (the CI runs Ubuntu and has not run yet), re-running any experiment, training under
torch 2.13, and the Docker/live stack. The torch 2.13 check supports using the upgraded lock; it does not
reproduce the results above. Details, advisory identifiers and commands:
[docs/security.md](docs/security.md).
