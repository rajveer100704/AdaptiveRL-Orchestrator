# Masked routing evaluation plan and capacity-critic ablation design

Status: **registered, not run** (2026-12-16). Nothing in this document is a result of the
evaluation it describes. All work is simulated (`cluster-sim-v1`); none of it is live-verified.

## 1. Masked routing (`ppo_masked`)

`rl/masked_router.py::MaskedPPORouter` wraps a frozen routing checkpoint (observation v1 or v2) and
restricts its choice to `ClusterSimulator.eligible_pools(now)`:

* eligible unmasked action: returned unchanged;
* deterministic (used in evaluation): highest-probability eligible action, renormalised in
  **logit space** (softmax over eligible logits; no underflow), ties -> lowest pool index;
* stochastic (not used here): one uniform draw from the router's own generator; an eligible unmasked
  sample is kept, otherwise the same draw is mapped onto the eligible distribution, giving exactly
  `p_j / sum(eligible p)`; no draw with one eligible action or in deterministic mode;
* empty eligible set: CPU (pool 0), as `ClusterSimulator._route`, which does not call the router
  in that state;
* non-finite or invalid probabilities raise `ValueError` (the runner records the episode as an error).

No checkpoint, existing policy class or fingerprinted file changes. Only `ppo_masked` episode keys
include the hash of `rl/masked_router.py`; all 1,396 stored episode keys still match.

### Configurations

`configs/experiments/masked_routing_dev.yaml` (seeds 6000-6009, 320 episodes) and
`configs/experiments/masked_routing_holdout.yaml` (seeds 7000-7019, 640 episodes). Identical
scenario files, overrides and traces for every strategy (traces are a pure function of scenario
and seed).

| strategy | router | checkpoint | scaler |
|---|---|---|---|
| least_loaded_static | least_loaded | - | static |
| ppo_v2_static | ppo | models/ppo_v2.zip (`472df9cb`) | static |
| s13_static | ppo | routing_sim_s13.zip (`576bbeb5`) | static |
| s13_masked_static | ppo_masked | routing_sim_s13.zip | static |
| ll_threshold | least_loaded | - | threshold |
| ppo_v2_threshold | ppo | models/ppo_v2.zip | threshold |
| s13_threshold | ppo | routing_sim_s13.zip | threshold |
| s13_masked_threshold | ppo_masked | routing_sim_s13.zip | threshold |

Metrics (existing fields, measurement window after warm-up): `latency_p50_s`, `latency_p95_s`,
`latency_p99_s`, `success_rate`, `successful_rps`, `cost_total`, `cost_per_successful_request`,
`util_cpu_pool`, `util_gpu_pool`, `util_quantized_pool`, `router_fallbacks`, `queue_backlog_mean`,
`queue_backlog_p95`, `share_cpu/gpu/quantized`.

Analysis: the existing aggregate (paired bootstrap 95 % CI over seeds, sign-flip permutation test,
Holm adjustment over comparisons x primary metrics, rank-biserial and Cohen's d_z), per family.
Primary comparisons: `s13_masked_threshold` vs `s13_threshold` and `s13_masked_static` vs
`s13_static`. Expected by construction (not a finding): identical outcomes outside
`worker_failures` where the unmasked policy never chose an ineligible pool on validation seeds;
`router_fallbacks` = 0 for `ppo_masked`.

Protocol: development seeds only check completeness and errors (no tuning: `ppo_masked` has no
parameters). The holdout is run once and reported whatever the result. One experiment at a time,
`workers: 2`, given ~0.75 GB free RAM.

### Seed inventory and leakage audit

| use | seeds | source |
|---|---|---|
| Phase 1 main experiment | 0-19 | `configs/experiments/main.yaml`, raw `main` (720 episodes) |
| smoke / CI smoke | 0-1 | `smoke.yaml` |
| regression dry run (pipeline default) | 0-4 | `regression_capacity_20261214T150329Z.json` |
| Phase 2 validation (selection) | 1000-1009 | `candidates_validation*.yaml`, raw (320) |
| routing decision diagnostics | 1000-1009 | `benchmarks/results/reports/routing_decisions/` |
| Phase 2 test ablation | 2000-2019 | `candidates_test_ablation.yaml`, raw (320) |
| regression gates | 3000-3009 | `regression_routing_20261216T075110Z.json`, `regression_capacity_20261216T075553Z.json` |
| capacity diagnostics (env reset seeds) | 5000-5015 | `benchmarks/results/reports/capacity_diagnostics/` |
| PPO training (vec-env seeds) | 11-29 | `models/candidates/*.meta.json` (s11-s13, s21-s22); 23, 31-33 attempted |
| training traces | [1,000,000, 2^31) | `rl/sim_env.py::_ScenarioSource` (randomized training scenarios) |
| **proposed development** | **6000-6009** | new |
| **proposed holdout** | **7000-7019** | new |

Evidence: no stored episode (1,396 across four raw sets, seeds 0-19, 1000-1009, 2000-2019) and no
seed field in any report JSON uses 6000-6009 or 7000-7019; a repository search for these numbers
finds only a 7000 MB model size. Trace streams are `SeedSequence([seed, salt, stream])`, so
neighbouring seeds do not share streams.

## 2. Capacity-critic ablation (design only; no training approved)

### Current recipe (from code and checkpoints)

* PPO (SB3 2.8.0) `MlpPolicy`: separate pi and vf MLPs 64-64 **tanh**, orthogonal init, shared
  flatten extractor; value head `Linear(64, 1)`; one Adam optimiser (eps 1e-5) for both.
* lr 3e-4 (constant), gamma 0.99, GAE lambda 0.95, clip 0.2, `clip_range_vf` None, ent 0.01,
  vf_coef 0.5, max_grad_norm 0.5, n_steps 256 x 8 envs = 2,048 transitions per update, batch 256,
  10 epochs: 80 gradient steps per update; 100,352 timesteps = 49 updates = 3,920 gradient steps.
* `normalize_advantage` True (SB3 default). **No `VecNormalize`**: observations are raw (bounded
  to [0, 1] by `capacity_obs_v2`), rewards and returns are unscaled.
* Reward per 5 s decision: `-cost - 0.05 * lost - 0.01 * slow` (SLO 1 s); episode 600 s = 120
  decisions, ended with `terminated=True` at a fixed time that is not in the observation.
* Explained variance (SB3 `explained_variance`): `1 - Var(returns - values) / Var(returns)` over
  each rollout, with GAE(lambda) returns and pre-update values. The diagnostic tool uses Monte Carlo
  discounted returns-to-go (gamma 0.99) and the trained critic on raw observations; correct,
  since no normalisation statistics exist.
* Training and diagnostic environments match (`ClusterCapacityEnv` with the same reward
  parameters). Evaluation wrapper `PPOScalerV2` acts every 5 s like training, but builds the
  observation after tick t's failures and lifecycle step (training: before). Pre-existing, small.

### Measured (diagnostic seeds 5000-5015, plus saturation probe)

* Critic outputs -83.87 +- 0.002 (s21) and -83.86 +- 0.001 (s22); return-to-go std 47 and 203.
* Second critic hidden layer: 100 % of activations |tanh| > 0.99, per-unit std ~1e-5; value
  head sum|w| = 82.8, bias -1.08 => output ~ -83.9 for every input.
* Mean |w| = 1.294 ~ 3,920 Adam steps x 3e-4 + initial ~0.125: consistent with every output
  weight moving at Adam's maximum rate in one direction for the whole run, i.e. the critic was
  still ramping toward the return scale when training stopped, by saturating its last hidden layer.

Interpretation (supported, not yet causal): unscaled returns of order 10^2 with tanh units bounded
by 1 and per-step Adam movement of ~lr leave the critic magnitude-limited after 3,920 steps; the
saturation removes input dependence, so explained variance is ~0 regardless of features. A missing
time-to-go feature cannot cause this; it limits the best achievable fit (held-out linear R^2 under
s21 0.45 without time, 0.74 with; under s22 0.045 vs 0.112).

### Four arms

| arm | change | obs dim | checkpoint compatibility |
|---|---|---|---|
| A0 baseline | current recipe, new seeds | 20 (v2) | loads with `PPOScalerV2` |
| A1 return scaling | `VecNormalize(norm_obs=False, norm_reward=True, gamma=0.99)` during training only | 20 (v2) | unchanged; no stats needed at inference |
| A2 time-to-go | append `1 - t / duration` | 21 (new v3) | needs a v3 builder and scaler class, `obs_version` detection by dimension, its own identity hash; v2 checkpoints untouched |
| A3 both | A1 + A2 | 21 (v3) | as A2 |

Everything else fixed: hyperparameters above, training scenario generator, reward weights,
SB3/torch versions. Seeds: three per arm from unused ranges (proposed 41-43, 51-53, 61-63, 71-73;
not registered). Budget and parallelism: **not selected** until memory is measured (earlier
8-process runs were killed by memory pressure).

### Predeclared acceptance criteria

Critic (primary, per seed):

1. mean SB3 `train/explained_variance` over the last 5 updates >= 0.3;
2. diagnostic explained variance on seeds 5000-5015 (16 episodes) >= 0.3;
3. not collapsed: critic output std across diagnostic inputs >= 5 and < 50 % saturated
   (|tanh| > 0.99) units in the last hidden layer.

An arm passes if >= 2 of 3 seeds meet all three. Predictions: A1 and A3 pass, A0 and A2 fail.
A2 passing would reinstate the time-to-go hypothesis; A1 failing would reject the scale
hypothesis. Either outcome is reported.

Policy (secondary; only for arms passing the critic criteria): not static (>= 1 spawn and >= 1
terminate across the 16 diagnostic episodes), spawn-block rate < 50 %, then the unchanged
regression `Guardrails` on 3000-3009. Any later comparison against heuristics needs new,
registered validation and holdout seeds; 1000-1009 and 2000-2019 are not reused for claims.
