# Why the shipped PPO checkpoints fail: investigation

Every number below is reproducible with `python -m rl.diagnostics` (writes
`benchmarks/results/reports/ppo_investigation/diagnostics.json`; routing-env rollouts use seeds
0-19, simulator observations come from `traffic_burst` seeds 0-2). Action probabilities are
softmax outputs of the checkpoint logits, computed by the NumPy re-implementation that is verified
bit-identical to SB3 (`tests/test_policies.py`).

Checkpoints investigated (unchanged; sha256):

| file | sha256 |
|---|---|
| `models/ppo_v2.zip` (routing) | `472df9cbbcd8bec164aa93c0f13c877252f832dae7ef3b260187bd26682e2fcf` |
| `models/ppo_capacity_v1.zip` (capacity) | `96da3cc6118d320eef934c7717edbcf027c490f5d9cf2509053ca3e232c9eb5e` |
| `models/ppo_v1.zip` (orphaned, no env) | `3c897eec59f4214f…` (full hash in the final report) |

Training configuration read from the checkpoints:

| | ppo_v2 | ppo_capacity_v1 |
|---|---|---|
| timesteps | 57,344 (4 envs; about 28 episodes of 2,000 steps) | 30,720 (1 env; about 51 episodes of 600 steps) |
| n_steps / batch / epochs | 2048 / 64 / 10 | 2048 / 64 / 10 |
| gamma / GAE lambda / clip | 0.99 / 0.95 / 0.2 | 0.99 / 0.95 / 0.2 |
| entropy coefficient | 0.0 | 0.01 |
| network | MLP 64-64 tanh (policy and value) | same |
| seed | not recorded | not recorded |

## 1. Routing policy (`ppo_v2`): optimal for an environment without congestion

**Cause: the training environment cannot produce the situations the policy is evaluated in, and
in that environment "always GPU" is the reward-optimal policy.** The checkpoint learned exactly
that.

1. **Queues never form in `rl/environment.py`.** Each step enqueues one request and then every
   pool immediately processes `min(len(queue), capacity)` requests, so a queue never exceeds one
   item. Over 20,000 states visited by the policy, every queue feature, the CPU and quantized load
   features, and the CPU and quantized warm flags are exactly 0. GPU load is constantly 0.1 and the
   GPU warm flag is constantly 1. Nine of the 14 inputs carry no information during training.
2. **The reward makes GPU dominant per request.** Fixed-action returns in the training env
   (20 seeds, 1,000 steps each):

   | policy | mean return, no failure storm | mean return, storm | mean penalty per step (latency / cost / cold starts / failures) |
   |---|---|---|---|
   | always CPU | -1,888 | -17,278 | 0.54 / 0.02 / 1.30 / 1.76 |
   | always GPU | **-254** | **-223** | 0.05 / 0.20 / 0.02 / 0.18 |
   | always quantized | -2,205 | -2,117 | 0.38 / 0.04 / 1.30 / 0.18 |
   | random | -1,488 | -6,604 | |
   | `ppo_v2` | **-254** | **-223** | identical to always GPU |

   The GPU cache (16 GB) holds all four models (11.5 GB), so after the first loads GPU never
   cold-starts, while the 8 GB CPU and quantized caches keep evicting (penalty 5 per cold start).
   The CPU-only "failure storm" (20 % of episodes, 80 % failure rate, penalty 20 per failure)
   pushes further away from CPU. Under this reward GPU is better in every state, so a constant
   policy is optimal.
3. **The policy is not collapsed; it simply never needed state.** On training states its mean
   action probabilities are CPU 0.10 / GPU 0.76 / quantized 0.14 (entropy 0.71 nats of a maximum
   1.10), with argmax = GPU in 100 % of states.
4. **It does not react to congestion.** Holding everything else at a typical state, P(GPU) moves
   from 0.48 to 0.50 (model 0) as the GPU queue feature goes from 0 to 1 (a full queue): GPU is the
   argmax at every point of the sweep (56 points, 4 models).
5. **Evaluation states are outside the training support.** In the simulator under least-loaded
   routing, every pool's load feature is 1.0 (slot occupancy) and queue features reach 0.14. In
   training, load was never above 0.1 and queues were always 0. There, `ppo_v2` still picks GPU
   for 99.7 % of requests (entropy 0.93 nats).

Not the cause, checked: observation layout and scaling are identical between the env, the live
`rl/feature_extractor.py` and the simulator's `routing_observation` (test-asserted); the action
mapping 0/1/2 = cpu/gpu/quantized matches in all three; checkpoint loading and inference are
exact (0 mismatches against `PPO.predict` on 4,000 states).

## 2. Capacity policy (`ppo_capacity_v1`): an untrained policy with a near-uniform action distribution

**Cause: optimisation failure (budget and exploration), plus an initial-state mismatch.** The
reward does **not** favour the observed over-provisioning.

1. **It is far from optimal in its own environment.** Deterministic rollout in
   `rl/capacity_environment.py`:

   | policy | return | modeled cost | timeouts | workers at end (cpu, gpu, quantized) |
   |---|---|---|---|---|
   | `ppo_capacity_v1` | -7,608 | 148.4 | 1,492 | 10, 0, 10 |
   | no-op (initial 1 CPU worker) | -14,871 | 6.0 | 2,973 | 1, 0, 0 |
   | best fixed topology from a grid search over 176 targets | **-81.3** | 81.3 | **0** | 2, 1, 1 |
   | maximum topology (10, 10, 10) | -579 | | | |

   The GPU pool starts empty and receives 20 % of traffic. The policy never spawns a GPU worker, so
   every GPU request eventually times out (all 1,492 timeouts).
2. **The reward penalises over-provisioning.** With the best GPU and quantized targets, return
   falls monotonically as the CPU target rises above 2 (-81 at 2, -123 at 10), and the maximum
   topology is 7x worse than the best one. Over-provisioning is not what the reward asks for. One
   timeout costs as much as 500 CPU worker-seconds (5.0 vs 0.01/s), which makes the reward steep
   but does not change the optimum.
3. **The action distribution is almost uniform.** Mean entropy per head along its own trajectory
   is 1.075, 1.096 and 1.094 nats against a maximum of 1.099 (at t=0: CPU 0.30/0.32/0.38,
   GPU 0.33/0.34/0.33, quantized 0.33/0.33/0.34). Deterministic evaluation takes the argmax of
   nearly equal logits, which yields a constant action stream: in the simulator it chose
   CPU = spawn, GPU = terminate, quantized = spawn in **100 %** of decisions (normal traffic,
   seed 0). Thirty thousand steps (about 51 episodes of a fixed, deterministic traffic profile) were
   not enough to move the policy away from its initialisation.
4. **The initial state differs.** The training env starts with one CPU worker and empty GPU and
   quantized pools; the simulator (and live stack) starts with one worker per pool. From the
   simulator's initial state the policy's argmax is [spawn, **terminate**, spawn]; from the
   training initial state it is [spawn, no-op, spawn]. Termination of the only GPU worker at t=0 in
   every evaluated episode comes from this unseen state together with the near-uniform head.
5. **Training-serving skew in the live autoscaler.** `rl/capacity_feature_extractor.py` computed
   utilisation as `active_requests / max_concurrency`; the training env uses
   `queue / (active * 50)`. Feature order and normalisation otherwise match. *Phase 2:* corrected
   in code (the extractor now uses `routing.policy_core.capacity_observation`, the training
   definition) and asserted by
   `tests/test_gateway_components.py::test_live_capacity_features_match_training_definition`; not verified against running services.

## 3. Hierarchical PPO

No separate cause: it inherits both failures. The capacity policy removes the GPU pool and the
routing policy keeps choosing GPU, so 2,300-4,900 decisions per episode hit an ineligible pool and
are re-routed at random by the safety fallback. The two policies were trained separately, in
environments with different traffic and lifecycle models.

Phase 2 did not change this: the candidates were also trained separately, and the only combined
result (routing s13 with capacity s22) mostly reflects s13 on a fixed three-worker topology.
Hierarchical PPO control has not been demonstrated.

## 4. What changes for the retrained candidates

| finding | change in `rl/sim_env.py` / `rl/train_sim.py` |
|---|---|
| no congestion in the routing env | train on `cluster-sim-v1` itself (request-level FIFO queues, real slot saturation); the env is test-verified to reproduce `ClusterSimulator.run()` exactly |
| delayed, noisy credit for routing decisions | immediate reward from the request's latency, predicted by replaying the chosen pool's FIFO queue on the simulator state (equals the realised latency for over 99 % of requests when no failure intervenes; test-verified) |
| uninformative observations | observation v2: eligibility, backlog per slot, busy share, warm flag, capacity per pool; arrival rates for capacity. All are observable in the live stack. |
| fixed traffic profile, one initial state | randomized training scenarios (rate, bursts, ramps, drops, failures, provisioning delay), disjoint from the evaluation families; validation and test on held-out seeds |
| too little capacity training | planned: 100k decisions with 8 parallel environments, 3 seeds, plus a control in the **original** capacity env with 10x budget. **Done: only seeds 21 and 22**; seed 23 and the control (31-33) were stopped by the host's memory-pressure protection, so "budget vs environment" remains open. Both critics stayed at explained variance about 0. |
| unrecorded seeds | every candidate has a `.meta.json` with seeds, reward weights, hyperparameters, versions and checkpoint sha256, and a `.progress.csv` with entropy, KL and explained variance per update |

Candidate results: [../benchmark_report.md](../benchmark_report.md), section 8. In short: the
retrained routing policy (s13) reacts to congestion and cuts p95 latency in every family, but costs
11-46 % more and fails the regression guardrails; the selected capacity candidate (s22) never scales
(a static 1/1/1 topology) and the other (s21) over-provisions. Both selected candidates are rejected.

All Phase 2 evidence is simulated and was produced with torch 2.11.0+cpu; none of it was re-run
under torch 2.13 (now pinned in `uv.lock`). A Windows-only check under torch 2.13.0+cpu loaded these
checkpoints and the originals, and their deterministic actions matched torch 2.11 on the same
observations; Linux was not tested and nothing was retrained ([security.md](security.md)). Docker
integration was not validated.
