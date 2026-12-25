# Eligible-pool fallback follow-up: experiment design (Phase 0)

Status: **Version 1.0 — signed off by the user on 2026-12-23; Phase 1 authorized.**
No code, training, evaluation or results exist for this experiment. The machine-readable
registration is
[`fallback_ranking_followup_registration.yaml`](fallback_ranking_followup_registration.yaml); if
this document and the registration disagree, the registration governs and the discrepancy is a
defect to fix.

Approval history: on 2026-12-17 the user approved the recommended decision set from the Draft 0.3
decision brief: D1-D12 approved, D13 rejected, and design changes C1 (Option M matrix), C2, C4,
C6, C7 and F3 approved (section 16). On 2026-12-23 the user signed off the registration (version
1.0) and authorized Phase 1; see the registration's approval history and execution environment.

Revision 0.4: user decisions recorded; K = 16 confirmatory checkpoints; dummy vec-env training;
Option M matrix (R1-R3 in `worker_failures` only, 340 episodes per checkpoint); D3 alternative
success criterion; post-divergence topology agreement; corrected R3 rationale; C2 outcome
categories; quality-degradation guard extended to H2-H4; exploratory p99 log-ratio and
conditional-fallback analyses; power recomputed for K = 16. Mandatory 7,094 episodes; 7,574 with
the approved optional D11 and D12.

Superseded draft history (traceability only, not current design): drafts 0.1-0.3 used K = 10
checkpoints, a full matrix of 700 episodes per checkpoint (640 without exploratory replay),
mandatory 9,734 episodes (9,894 with the retroactive check, 10,274 with all optional activities,
including a 200-episode holdout self-replay and a 180-episode development screening), an exact
test over 1,024 sign patterns, an 8 of 10 favourable / 3 or more unfavourable consistency rule, a
success lower bound >= +0.005 and an R3 rationale based on 80 / 60 / 26.7 requests/s. Draft 0.1
power claims (about 0.8 and 0.35) were corrected in draft 0.2.

## 1. Background and the question

The masked-routing holdout (`masked_routing_holdout`, seeds 7000-7019, 640 episodes, two
execution segments) found that, in `worker_failures` only, restricting the frozen
`routing_sim_s13` policy to eligible pools (`ppo_masked`) improved success rate (+2.9 pp static,
+1.9 pp threshold) and p99 latency (-68 %, -61 %) relative to the unmasked policy. The causal
audit showed:

* All exogenous randomness is pre-drawn in the trace and replayed identically; the only runtime
  generator either arm touches is the simulator's `policy_rng`, used solely by the fallback.
* The unmasked baseline never sent requests to ineligible pools: the simulator replaced each
  ineligible pick with a **uniform random** eligible pool. The measured effect is therefore
  "policy-ranked eligible fallback versus uniform random eligible fallback".
* Static capacity isolated the direct routing effect (topology, eligibility and crash targets
  identical in 20/20 seeds); threshold capacity measured a total effect including downstream
  scaling changes.
* One checkpoint, selected among three, was evaluated. `ppo_masked` decides with
  `argmax(softmax(logits))` while the unmasked router uses `argmax(logits)`; these can in
  principle differ on near-ties.

The follow-up asks four questions: (A) does an exact eligible-logit rule settle the numerical
question, (B) does policy ranking add value beyond a fixed configuration-informed priority and
relative to a load-aware heuristic, (C) does the benefit generalize across independently trained
checkpoints, and (D) how much of the threshold effect survives when capacity actions are held at
the baseline's values.

## 2. Draft 0.4 design summary

* **Confirmatory family:** exactly 5 contrasts x 2 primary metrics = 10 one-sided tests, Holm at
  one-sided alpha 0.025, one-sided familywise error rate 0.025 (section 3).
* **Checkpoints:** 16 new confirmatory checkpoints (seeds 40-160, step 8, `dummy` vec-env);
  s11-s13 exploratory, never pooled (section 6).
* **Matrix (Option M):** R0 in all four families; R1-R3 in `worker_failures` only; 340 episodes
  per checkpoint (section 7).
* **Capacity designs:** static = direct routing effect; natural threshold = total effect; action
  replay = action-controlled sensitivity comparison with a post-divergence topology check
  (section 5).
* **Workload:** mandatory 7,094 episodes; 7,574 with the approved optional D11 and D12 (D13
  rejected).

## 3. Hypotheses and confirmatory family

All confirmatory contrasts are computed in `worker_failures`; d = A - B per (checkpoint, seed);
A is always R1. Delta_k is the mean of d over the 20 holdout seeds of checkpoint k (metric
units); rho_k = Delta_k / (mean of B over those seeds) is the relative change.

| Test | Contrast | Capacity | Metric | Type | H0 | H1 | Statistic |
|---|---|---|---|---|---|---|---|
| H1s.success_sup | R1 vs R0 | static | success_rate | superiority | mu <= 0 | mu > 0 | Delta |
| H1s.p99_ni | R1 vs R0 | static | latency_p99_s | non-inferiority, +10 % | mu >= +0.10 | mu < +0.10 | rho |
| H1t.success_sup | R1 vs R0 | natural threshold | success_rate | superiority | mu <= 0 | mu > 0 | Delta |
| H1t.p99_ni | R1 vs R0 | natural threshold | latency_p99_s | non-inferiority, +10 % | mu >= +0.10 | mu < +0.10 | rho |
| H2.success_sup | R1 vs R3 | static | success_rate | superiority | mu <= 0 | mu > 0 | Delta |
| H2.p99_sup | R1 vs R3 | static | latency_p99_s | superiority | mu >= 0 | mu < 0 | Delta |
| H3.success_ni | R1 vs R2 | static | success_rate | non-inferiority, -0.5 pp | mu <= -0.005 | mu > -0.005 | Delta |
| H3.p99_ni | R1 vs R2 | static | latency_p99_s | non-inferiority, +10 % | mu >= +0.10 | mu < +0.10 | rho |
| H4.success_sup | R1 vs R0 | threshold, R0's actions replayed into R1 | success_rate | superiority | mu <= 0 | mu > 0 | Delta |
| H4.p99_sup | R1 vs R0 | threshold, R0's actions replayed into R1 | latency_p99_s | superiority | mu >= 0 | mu < 0 | Delta |

Exactly 10 tests (confirmatory_test_count 10); each has one contrast, one capacity design, one
metric, one direction and at most one margin. Holm is applied across exactly these ten one-sided
p-values at one-sided alpha 0.025, so the one-sided familywise error rate is 0.025 (D5). The
hypotheses distinguish three kinds of evidence: H1s/H1t against uniform random fallback, H2
against a fixed configuration-informed priority (R3), and H3 non-inferiority to a load-aware
baseline (R2). Not confirmatory: p99 superiority for H1s/H1t, R2 vs R0, R3 vs R0, every contrast
with H-LL, threshold versions of H2/H3, the three non-worker-failure families (structural identity
verification only), all secondary metrics, harm checks and exploratory analyses, and every result
on the exploratory checkpoint set.

## 4. Arms

| Arm | Router | Eligible original pick | Ineligible original pick | Random draws |
|---|---|---|---|---|
| R0 | `ppo` (existing `PPORouterV2`) | argmax(logits) | simulator: uniform random eligible pool from `policy_rng` | yes (fallback only) |
| R1 | `ppo_rank` (new) | identical to R0 | argmax of logits over eligible pools | none |
| R2 | `ppo_ll` (new) | identical to R0 | least-loaded eligible pool | none |
| R3 | `ppo_fixed` (new) | identical to R0 | first eligible pool in the priority order [gpu, quantized, cpu] | none |
| H-LL | `least_loaded` (existing) | - | - | none |

### R3 priority order (D1): APPROVED BY USER — DRAFT 0.4

Order: **[gpu, quantized, cpu]**. R3 is a pre-specified **configuration-informed static priority
baseline**, not a generic deterministic fallback: it encodes configuration knowledge about the
pools, so H2 asks whether the policy's ranking adds value beyond that knowledge.

Rationale (F3, recomputed from the simulator): the service time of a request is
`base_service_s + complexity_service_s x complexity` (`rl/cluster_sim.py:322`), with complexity
uniform on [0.1, 0.9] (`rl/scenarios.py:286`, mean 0.5) and `complexity_service_s` = 0.10 s for
every pool (`configs/scenarios/_base.yaml`). Each pool starts with one worker and static capacity
keeps it at one, so the static pool capacity equals that worker's slots / mean service time
(model-load time on cache misses excluded):

| Pool | Slots | Mean service time | Static pool capacity | Quality degradation |
|---|---|---|---|---|
| gpu | 4 | 0.05 + 0.05 = 0.10 s | 40 requests/s | 0 |
| quantized | 6 | 0.10 + 0.05 = 0.15 s | 40 requests/s | 0.05 |
| cpu | 8 | 0.30 + 0.05 = 0.35 s | 22.9 requests/s | 0 |

GPU and quantized are tied on throughput; GPU is placed first for its lower per-request service
time and zero quality degradation, and CPU is last as the slowest pool. The draft 0.3 figures
(80 / 60 / 26.7 requests/s) used `base_service_s` alone and are superseded.

Implications: in `worker_failures` the GPU pool is fully crashed at t = 300 s (correlated crash,
fraction 1.0), so R3 then sends fallbacks to the quantized pool, which raises
`quality_degradation_mean`; the quality guard now applies to H2 (C7). s13 routed about 87 % of
requests to GPU in the holdout, so most fallbacks choose between quantized and CPU, where R0's
uniform draw sends about half to the slowest pool.

| Alternative considered | Order | Consequence |
|---|---|---|
| Pool index | [cpu, gpu, quantized] | arbitrary; CPU (slowest) first; weak control |
| Descending slots | [cpu, quantized, gpu] | CPU first; strawman |
| Ascending cost per second | [cpu, quantized, gpu] | same as descending slots |
| Quality-preserving | [gpu, cpu, quantized] | avoids quality degradation but falls back to CPU first |

The order is fixed before any follow-up data exist and is never revised from results.

### 4.1 Exact eligible-logit rule (R1)

* The unmasked choice is computed by the same helper as `NumpyMlpPolicy.act`
  (`rl/policies.py:105-112`): `np.argmax(logits)`.
* If that pool is eligible it is returned unchanged, so R1 == R0 on every such decision by
  construction.
* Otherwise: `np.argmax(np.where(eligible_mask, logits, -np.inf))`. Ties resolve to the lowest
  pool index, the same numpy semantics as R0. `-inf` masking cannot underflow or overflow and
  cannot create ties.
* Softmax probabilities, if wanted, are computed by log-sum-exp over eligible logits and used
  only for logging. No routing decision uses them.
* Empty eligible set: unchanged simulator behaviour (`rl/cluster_sim.py:520-522`, request to the
  CPU queue, router not called).
* `rl/masked_router.py` (`ppo_masked`, hash `b2419abbcb732cc7`) is not modified, so the holdout
  remains reproducible.
* Each decision logs both `argmax(logits)` and `argmax(softmax(logits))`; `n_rank_discrepancy`
  counts disagreements. The approved optional retroactive check (D11: R1 on the 160 masked holdout
  tasks) would settle whether the published holdout was affected.

## 5. Capacity designs, estimands and topology agreement

| Design | Scaler | Estimand | Scope |
|---|---|---|---|
| Static | `static` | direct routing effect; topology fixed (verified 20/20 in the holdout) | R0 all families; R1-R3 `worker_failures` |
| Natural threshold | `threshold` (defaults in `routing/policy_core.py:106-113`, `min_workers` = 1) | total effect: direct + downstream scaling + changed failure targets | R0 all families; R1-R3 `worker_failures` |
| Action replay | none at runtime; R0's per-decision-tick actions applied via `step_tick(t, capacity_actions)` (`rl/cluster_sim.py:530-536`) | **action-controlled sensitivity comparison** | `worker_failures`, arms R1-R3 |

Replay is not a formal decomposition of direct and mediated effects: `terminate` chooses the
worker with the fewest in-flight requests, crash targets index the current live-worker set
(`_select`, `rl/cluster_sim.py:367-372`), and spawns can be blocked differently (cooldown and
per-pool maximum depend on the live set). In addition, the simulator's own floor is
`min_workers_per_pool: 0` (`configs/scenarios/_base.yaml`, `ClusterSimulator.terminate`) while the
natural scaler only terminates above one worker, so a replayed terminate that meets a pool with one
live worker can empty it, which the natural scaler never does. These replay-created empty-pool
events are recorded and reported.

### 5.1 Topology agreement (D2): APPROVED BY USER — DRAFT 0.4

* **Decision ticks:** t = 0, 1, ..., 599 (`decision_interval_s: 1`, `duration_s: 600` in
  `configs/scenarios/_base.yaml`; no family overrides them).
* **Snapshot point:** inside `step_tick`, after `_apply_failures` and `_lifecycle`, before
  capacity actions are applied.
* **Canonical representation (count level):** for each pool (cpu, gpu, quantized), the number of
  workers that are PROVISIONING; WARMING; ACTIVE and healthy at t; ACTIVE and not healthy at t
  (stalled); DRAINING; FAILED but still visible to the control plane (crash not yet detected, as
  in `visible_active`); plus the eligible-pool set at t as a 3-bit mask. Excluded: TERMINATED
  workers, FAILED workers no longer visible, worker ids, model caches, in-flight requests and slot
  timers.
* **Pairing and divergence:** each R1 action-replay episode is paired with its R0
  natural-threshold source (same checkpoint and seed). The divergence point is the first routing
  decision (same request index in both episodes) at which the two select different final pools,
  found from the stored unusual-decision rows; before it every decision is identical. t_div is
  the first decision tick at or after that decision's arrival time.
* **Primary measure:** post-divergence agreement A_post_e = share of ticks t_div..599 whose
  count-level snapshots are equal, as a percentage. A pair with no routing divergence before
  tick 600 is assigned 100 %, and the number of such pairs is reported separately.
* **Primary threshold:** median A_post_e over the 320 R1 action-replay `worker_failures` episodes
  (16 checkpoints x 20 seeds) >= 90 %.
* **Secondary:** whole-episode agreement over all 600 ticks; percentage of episodes below 90 %
  (post-divergence and whole-episode); identity-level agreement (sorted tuples of pool, worker id,
  state, healthy, visible; reported only); replay-created empty-pool events; first divergence
  tick; agreement over the metric window (t >= 60); R2/R3 replay agreement.
* **Missing snapshots:** each episode must contain exactly 600 snapshots indexed 0-599; a missing
  snapshot counts as disagreement, is never dropped from the denominator, and flags the episode as
  an instrumentation defect (gate G3, rerun after a documented fix).
* **Consequence:** H4 is always tested and stays in the Holm family. Only if the primary threshold
  is met may H4 be read as a routing benefit with capacity actions held at R0's values, and then
  only as an action-controlled sensitivity comparison, not a formal decomposition of direct and
  mediated effects. Otherwise it is reported as "action replay did not hold topology".

Other manipulation checks: action realization agreement (share of replayed ticks whose realized
spawns and terminations equal the source) and R0 self-replay, which must be bit-identical to R0
natural threshold (G0, development, optional D12). The difference natural-threshold minus
action-replay is reported only as a heuristic indication of the scaling-mediated share; effects
need not be additive.

## 6. Checkpoints

Confirmatory population (D6, D7): 16 checkpoints trained with
`python -m rl.train_sim --kind routing --seed S --timesteps 300000 --vec dummy` (same algorithm,
budget and hyperparameters as s11-s13: 303,104 timesteps after rounding, 8 environments,
observation v2).

| Training seed | Vec-env seeds | Training seed | Vec-env seeds |
|---|---|---|---|
| 40 | 40-47 | 104 | 104-111 |
| 48 | 48-55 | 112 | 112-119 |
| 56 | 56-63 | 120 | 120-127 |
| 64 | 64-71 | 128 | 128-135 |
| 72 | 72-79 | 136 | 136-143 |
| 80 | 80-87 | 144 | 144-151 |
| 88 | 88-95 | 152 | 152-159 |
| 96 | 96-103 | 160 | 160-167 |

Reserve seeds: 168 (vec-env 168-175) and 176 (176-183). All 18 blocks (40-183) are pairwise
disjoint and disjoint from the 11-33 range used or attempted before, the development seeds
8000-8004 and the holdout seeds 9000-9019. Training scenarios are drawn from each environment's own
generator (`rl/sim_env.py:147-150`, `reset` at 185-189), seeded from the vec-env seed
(`rl/train_sim.py:78`), so every checkpoint has its own training-scenario streams; s11-s13 share 6
of 8.

Vec-env mode `dummy` (D7): `rl/train_sim.py` supports `--vec subproc` and `--vec dummy`; `dummy`
keeps all 8 environments in one process (RAM safety with about 1-2 GB available) and is used for
all 16 checkpoints so the confirmatory set has one training mode. s11-s13 were trained with
`subproc`; matching them is not required because they are never pooled. The training-time
penalty of `dummy` is an unmeasured estimate (section 9); no retraining comparability experiment
is planned.

Rules:

* Every valid confirmatory checkpoint is evaluated; no selection on performance. All 16 stay in
  the primary population, including any without ineligible picks (C4).
* Hashes are frozen in the registration (dated amendment) before any evaluation, including
  development.
* Exclusion only for technical failure (training error, non-finite weights, wrong
  observation/action space, missing or inconsistent metadata including the vec-env mode): retry
  the same seed once, then use the next reserve seed (168, then 176). Every attempt is recorded.
* s11, s12, s13 are exploratory only: s13 was selected as the best of the three on validation
  seeds 1000-1009, and the three share most of their training streams. Their results are reported
  separately and never pooled with the confirmatory estimate.

## 7. Experimental matrix and episode arithmetic (Option M)

Seeds: development 8000-8004, holdout 9000-9019. Neither range appears as a seed in any raw
record (raw evaluation seeds: 0-19, 1000-1009, 2000-2019, 6000-6009, 7000-7019), config, source
file or doc. Families: `normal_nonstationary`, `traffic_burst`, `worker_failures`,
`delayed_provisioning`.

**Structural basis (C1, D9).** Outside `worker_failures` every pool always has at least one
healthy ACTIVE worker: each pool starts with one ACTIVE worker (`rl/cluster_sim.py:211-215`), the
three other families inject no crash, stall or random-crash events, healthy workers refresh their
heartbeat every 5 s against a 15 s timeout, the static scaler never terminates, and the threshold
scaler terminates only above `min_workers` = 1 (`routing/policy_core.py:113,138`). No ineligible
pick can therefore occur there, and R1, R2 and R3 behave identically to R0. R0 keeps all four
families; the three other families provide structural and identity verification (G0, G2, G3),
**not** independent evidence of a routing benefit, and the follow-up does not evaluate routing
differences in them.

Per checkpoint, holdout:

| Block | Arms | Families | Capacity | Seeds | Episodes |
|---|---|---|---|---|---|
| R0 | R0 | 4 | static, natural threshold | 20 | 1 x 4 x 2 x 20 = 160 |
| R1-R3 | R1, R2, R3 | `worker_failures` | static, natural threshold | 20 | 3 x 1 x 2 x 20 = 120 |
| Action replay | R1, R2, R3 | `worker_failures` | threshold action replay | 20 | 3 x 1 x 20 = 60 |
| **Total per checkpoint** | | | | | **340** (280 without replay) |

Mandatory:

| Block | Calculation | Episodes |
|---|---|---|
| Primary holdout | 16 checkpoints x 340 = 5,440 + H-LL (2 capacity x 4 families x 20 seeds = 160) | **5,600** |
| Exploratory holdout (D10) | 3 checkpoints (s11-s13) x 340, replay included (3 x 280 = 840 without) | **1,020** |
| Development | 2 checkpoints (s13, seed 40) x [4 arms x 4 fam x 5 seeds static (80) + 4 x 4 x 5 natural threshold (80) + 3 arms x 1 fam x 5 replay (15) + R0 x 1 fam x 5 self-replay (5)] = 2 x 180 = 360; + H-LL 2 capacity x 4 fam x 5 seeds = 40; full arm-by-family identity check | **400** |
| G0 verification (separate root) | regression: 8 holdout strategies x 4 families x 2 seeds (7000, 7001) = 64; self-replay: 2 checkpoints (s12, s13) x 1 family x 5 dev seeds = 10 | **74** |
| **Mandatory total** | 5,600 + 1,020 + 400 + 74 | **7,094** |

Optional (approved for inclusion; execution needs its own authorization):

| Activity | Calculation | Episodes |
|---|---|---|
| D11 retroactive R1 check (separate root) | 2 capacity settings (static, threshold) x 4 families x 20 holdout seeds 7000-7019 | 160 |
| D12 holdout R0 self-replay (separate root) | 16 confirmatory checkpoints x `worker_failures` x 20 seeds | 320 |
| D13 development screening | rejected by the user | 0 |

| Total | Episodes |
|---|---|
| Mandatory | **7,094** |
| Mandatory + approved optional (D11, D12) | **7,574** |

Replay scope (D9): action replay runs in `worker_failures` only, for the structural reason above.
It is never expanded automatically; D13 (development screening) was rejected because it could not
find ineligible picks in the other families.

## 8. Power and test resolution (K = 16)

All numbers in this section are model-based planning calculations, not results. They use the
registered exact sign-flip procedure (all 65,536 sign patterns per replicate) with
`default_rng(12345)`; the code reproduced the published draft 0.3 K = 10 values within Monte Carlo
error before being applied to K = 16.

### 8.1 Discrete resolution (exact)

With K = 16 there are 2^16 = 65,536 equally likely sign patterns under H0, so p-values are
multiples of 1/65,536 and the **smallest attainable p is 1/65,536 = 0.0000153**. Holm thresholds
at one-sided alpha 0.025 for steps 1-10 are 0.0025, 0.00278, 0.00313, 0.00357, 0.00417, 0.005,
0.00625, 0.00833, 0.0125, 0.025, i.e. 163.84, 182.04, 204.8, 234.06, 273.07, 327.68, 409.6,
546.13, 819.2, 1,638.4 in units of 1/65,536. None is an attainable p-value, so "<" versus "<="
never matters. The first Holm step passes if at most 163 of the 65,536 patterns reach the observed
mean, which no longer requires near-unanimous checkpoint effects.

Checkpoint consistency rules (D6) keep the proportions of the K = 10 rule: acceptance requires at
least ceil(0.8 x 16) = 13 of 16 favourable checkpoints; an H1 hypothesis is not accepted if
ceil(0.3 x 16) = 5 or more of 16 have a negative effect. With exactly 4 negative checkpoints and
other criteria unmet, the outcome is inconclusive.

### 8.2 Power by standardized effect (exact test, 20,000 replicates)

Planning assumption: checkpoint values are Normal with standardized mean dz (mean / SD of the
checkpoint values).

| dz | Holm step 1 (alpha 0.0025) | alpha 0.005 | Holm step 10 (alpha 0.025) | P(>= 13/16 favourable) |
|---|---|---|---|---|
| 0.5 | 0.148 | 0.220 | 0.472 | 0.229 |
| 1.0 | 0.741 | 0.836 | 0.964 | 0.760 |
| 1.5 | 0.988 | 0.996 | 1.000 | 0.981 |
| 2.0 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3.0 | 1.000 | 1.000 | 1.000 | 1.000 |

### 8.3 H1 success-rate scenarios under the approved D3 criterion (20,000 replicates)

Assumptions (planning, not data): checkpoint effects ~ Normal(mu, tau), plus seed-level noise with
SE = SD(d) / sqrt(20) measured in the frozen s13 holdout (0.0026 static, 0.0023 threshold). "Joint"
= test passes at the stated Holm step AND >= 13/16 favourable AND point estimate >= +0.005 AND
lower bound > 0. The lower bound is approximated by a t-interval (t(0.975, 15) = 2.131), **not** the
hierarchical bootstrap, so it is indicative only; the joint figure covers the success criteria only
(not the p99 test or harm guards). Static (H1s) shown; threshold (H1t) checks at (1.0, 1.0) and
(2.0, 2.0) were within 0.02. The last column shows the superseded draft 0.3 rule (lower bound
>= +0.005) for comparison only.

| mu (pp) | tau (pp) | Test, step 1 | Test, step 10 | >= 13/16 favourable | Point >= +0.5 pp | Lower bound > 0 | Joint (step 1) | Joint (step 10) | Superseded rule: bound >= +0.5 pp |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.0 | 1.000 | 1.000 | 0.999 | 0.506 | 1.000 | 0.506 | 0.506 | 0.026 |
| 0.5 | 0.5 | 0.601 | 0.913 | 0.651 | 0.499 | 0.913 | 0.417 | 0.440 | 0.026 |
| 1.0 | 0.5 | 1.000 | 1.000 | 0.997 | 1.000 | 1.000 | 0.996 | 0.997 | 0.908 |
| 1.0 | 1.0 | 0.698 | 0.953 | 0.730 | 0.973 | 0.953 | 0.636 | 0.727 | 0.437 |
| 2.0 | 1.0 | 1.000 | 1.000 | 0.999 | 1.000 | 1.000 | 0.999 | 0.999 | 1.000 |
| 2.0 | 2.0 | 0.721 | 0.957 | 0.748 | 0.999 | 0.957 | 0.659 | 0.745 | 0.788 |
| 3.0 | 1.0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3.0 | 2.0 | 0.989 | 1.000 | 0.980 | 1.000 | 1.000 | 0.975 | 0.980 | 0.996 |

Reading: at a true effect equal to the practical threshold (0.5 pp) the approved point-estimate
criterion passes about half the time, as intended; the superseded bound rule passed about 2.5 % of
the time. Between-checkpoint heterogeneity (tau), not seeds, limits power; with tau equal to mu the
joint probability is about 0.64-0.75. The s13 effects (2.9 pp static, 1.9 pp threshold) came from
a checkpoint selected as the best of three, so effects at new checkpoints may be smaller; that is a
risk, not a result.

### 8.4 p99 non-inferiority sensitivity (H3 is the case of concern; 10,000 replicates)

No defensible prospective power estimate exists for the p99 non-inferiority tests: the mean and
between-checkpoint spread of rho_k are unknown for the new comparisons, particularly R1 versus R2
(H3.p99_ni). In the frozen holdout, p99 of the eligibility-aware arm varied strongly across seeds
(s13 masked static: mean 1.20 s, SD 1.09 s), so the spread of per-checkpoint rho_k could plausibly
lie anywhere from about 0.05 to 0.4 depending on the unknown pairing correlation. The table gives
power (Holm step 1 / Holm step 10) for H1: mu_rho < +0.10 when rho_k ~ Normal(mu_rho, SD); the
Normal model ignores the skew of ratio statistics (see the exploratory log-ratio analysis).

| mu_rho \ SD of rho_k | 0.05 | 0.10 | 0.20 | 0.30 | 0.40 |
|---|---|---|---|---|---|
| -0.20 | 1.000 / 1.000 | 1.000 / 1.000 | 0.990 / 1.000 | 0.729 / 0.960 | 0.414 / 0.800 |
| -0.10 | 1.000 / 1.000 | 1.000 / 1.000 | 0.735 / 0.959 | 0.311 / 0.696 | 0.142 / 0.459 |
| -0.05 | 1.000 / 1.000 | 0.988 / 1.000 | 0.414 / 0.804 | 0.141 / 0.469 | 0.065 / 0.295 |
| 0.00 | 1.000 / 1.000 | 0.733 / 0.961 | 0.146 / 0.460 | 0.051 / 0.232 | 0.026 / 0.156 |
| +0.05 | 0.739 / 0.961 | 0.149 / 0.469 | 0.026 / 0.148 | 0.015 / 0.087 | 0.008 / 0.067 |

Reading: if R1 and R2 have equal p99 on average (mu_rho = 0), H3.p99_ni is well powered only when
the checkpoint-level spread is about 0.10 or less; at a spread of 0.20 or more it is likely to fail
even with no true difference. **H3 is therefore not claimed to be adequately powered**, and a
failure to establish H3 non-inferiority must not be read as evidence that R2 is better. The same
table applies to H1s.p99_ni and H1t.p99_ni, where large improvements (as in the s13 holdout) would
make the tests easy to pass.

## 9. Compute, memory and disk estimates (uncertain)

**Measured facts** (frozen holdout records and repository, this laptop, 1 worker): mean episode
wall time s13_static 5.47 s, s13_masked_static 5.86 s, s13_threshold 3.12 s,
s13_masked_threshold 6.15 s, least-loaded 1.96-2.19 s; holdout segment 2 averaged 3.65 s per
episode. Mean JSONL record 27,237 B (17,431,508 B / 640). Mean requests per episode in
`worker_failures`: 21,501. Ineligible-pick share in `worker_failures`: mean 5.8 % / max 10.6 %
(s13 static), 2.8 % / 5.3 % (threshold). Training wall time 247-370 s per checkpoint (s11-s13,
`subproc`). Checkpoint size 164,318 B. Free disk on 2026-12-17: 7.4 GB.

**Planning assumptions** (not measured): PPO episode 5.2-6.2 s with instrumentation overhead
x1.1-1.5, so 5.72-9.30 s effective; H-LL 2.2-3.3 s; G0 regression 4.0-5.5 s; `dummy` training
1x-4x the measured `subproc` time; unusual-decision rows 925 (typical) to 2,308 (worst) per
`worker_failures` PPO episode, 48 B per row; sidecar compression up to 3x.

Runtime (estimates):

| Activity | Calculation | Hours |
|---|---|---|
| Training (`dummy`) | 16 x 247 s (1x) to 16 x 370 s x 4 | 1.10-6.58 |
| Primary holdout, PPO | 5,440 x 5.72-9.30 s | 8.64-14.05 |
| Primary holdout, H-LL | 160 x 2.2-3.3 s | 0.10-0.15 |
| Exploratory holdout | 1,020 x 5.72-9.30 s | 1.62-2.64 |
| Development | 360 x 5.72-9.30 s + 40 x 2.2-3.3 s | 0.60-0.97 |
| G0 verification | 64 x 4.0-5.5 s + 10 x 5.72-9.30 s | 0.09-0.12 |
| **Mandatory** | | **12.1-24.5** |
| Optional D11 | 160 x 5.72-9.30 s | 0.25-0.41 |
| Optional D12 | 320 x 5.72-9.30 s | 0.51-0.83 |
| **Mandatory + approved optional** | | **12.9-25.7** |

Reserve-seed retraining, if needed, adds one training run each.

Disk (mandatory, estimates):

| Item | Calculation | Size |
|---|---|---|
| Raw JSONL | 7,094 x 27,237 B | 193 MB |
| Unusual-decision rows | (19 checkpoints x 220 + 120 development + 26 G0) = 4,326 `worker_failures` PPO episodes x 925-2,308 rows x 48 B | 192-479 MB uncompressed |
| Full decision dumps (D8) | 209 episodes x 21,501 decisions x 48 B | 216 MB uncompressed |
| Topology snapshots | 19 checkpoints x 200 threshold episodes (80 R0 natural + 60 R1-R3 natural + 60 replay) = 3,800 x 600 ticks x 8 B | 18 MB |
| Aggregates and reports | holdout reference: 1.56 MB + 1.64 MB per 640 episodes; more comparisons here | 30-100 MB (uncertain) |
| Checkpoints | 16 x 164,318 B + metadata | about 3 MB |
| **Mandatory total** | low: sidecars compressed 3x and 30 MB aggregates; high: uncompressed and 100 MB | **0.38-1.01 GB** |

Approved optional D11 and D12 add at most about 55 MB (13 MB records, up to 40 MB sidecar rows,
2 MB snapshots, worst case).

Memory: no RAM measurement exists for these runs. Evaluation uses one worker process and
`dummy` training keeps all environments in one process. Safeguards: at least 3 GB free disk and
1.5 GB available RAM at the start of each segment; stop only the experiment's own process below
1.5 GB free disk, at a record boundary; never delete anything to make room.

## 10. Instrumentation (Phase 1)

Per decision (compressed sidecar per episode, referenced by path and sha256 in the record):
request index, time, the three logits as float64, `argmax_logits`, `argmax_softmax`, eligibility
mask, original pool, final pool, flags (original eligible, override, empty eligible set, random
fallback with draw index) and the rule used. Full rows are stored only for unusual decisions
(ineligible original pick, empty set, rank discrepancy). A rolling sha256 over all decisions, in
a canonical byte encoding, makes the full sequence verifiable by deterministic replay. Full
decision dumps (D8): `worker_failures` only, seed 9000, 11 episodes per checkpoint for 19
checkpoints = 209 episodes.

Per episode:

* `n_decisions`, routed requests, `n_orig_ineligible`, `n_override`, `n_empty_eligible`,
  `n_random_fallback`, `n_rank_discrepancy`, final-pool shares among overrides, decision hash;
* `router_fallbacks` split into `fallback_ineligible` and `fallback_empty` (their sum must equal
  the old counter);
* minimum eligible-pool count over all decisions (structural check, G3);
* intended capacity actions per decision tick (run-length encoded), realized spawns,
  terminations, blocked spawns and lifecycle events;
* all threshold episodes (natural and replay): 600 canonical topology snapshots (count level,
  plus an identity-level hash);
* action-replay episodes: source episode key, source action-sequence sha256, first divergence tick
  and replay-created empty-pool events.

Per run: provenance written at **run start** (git, code fingerprint, configs, lock, checkpoints,
environment), so an interrupted segment still has a manifest, plus the existing end-of-run
manifest. Instrumentation touches fingerprinted files (`rl/cluster_sim.py`, `rl/policies.py`), so
G0 must show bit-identical metrics on frozen holdout tasks before any new run.

## 11. Statistical analysis plan

**Test procedure (all 10 confirmatory tests).** For checkpoint values X_k (Delta_k or rho_k) and
boundary c, form Y_k = X_k - c and enumerate all 2^16 = 65,536 sign vectors e (observed pattern
included; tolerance 1e-12):

| Test type | Y_k | H0 / H1 | One-sided p |
|---|---|---|---|
| success superiority | Delta_k | mu <= 0 / mu > 0 | #{e: mean(e Y) >= mean(Y)} / 65,536 |
| p99 superiority | Delta_k | mu >= 0 / mu < 0 | #{e: mean(e Y) <= mean(Y)} / 65,536 |
| success non-inferiority | Delta_k + 0.005 | mu <= -0.005 / mu > -0.005 | #{e: mean(e Y) >= mean(Y)} / 65,536 |
| p99 non-inferiority | rho_k - 0.10 | mu_rho >= +0.10 / mu_rho < +0.10 | #{e: mean(e Y) <= mean(Y)} / 65,536 |

Assumption: under the boundary of H0, Y_k is symmetric about 0 (sign-exchangeable). This is a
symmetry test, not a randomization test: checkpoints are not randomized to arms. The assumption is
weakest for the ratio-based rho_k.

**P-value convention (D5).** One-sided p-values are used directly in Holm across exactly the ten
confirmatory tests at one-sided alpha 0.025; the **one-sided familywise error rate is 0.025**
(registration fields `alpha_one_sided: 0.025`, `familywise_error_rate_one_sided: 0.025`,
`correction: holm`, `confirmatory_test_count: 10`). *Explanatory equivalence, not a second
family:* for directional tests fixed in advance, one-sided 0.025 has the same stringency as a
conventional two-sided 0.05 test; no separate two-sided family or 0.05 error rate is tested.

**Confidence bounds.** Hierarchical percentile bootstrap, 10,000 resamples, `default_rng(0)`:
resample the 16 checkpoints with replacement, then seeds within each resampled checkpoint (rho_k
recomputed per resampled checkpoint). One-sided 97.5 % bounds: 2.5th percentile for "mu > c"
tests, 97.5th percentile for "mu < c" tests. Two-sided 95 % intervals for secondary results.

**Pass rule.** A confirmatory test passes if its Holm-adjusted one-sided p < 0.025 **and** its
one-sided 97.5 % bound lies on the alternative side of c; if they disagree, the test fails.

**Secondary.** Holm within each metric across the `worker_failures` contrasts among R0-R3 (both
capacity designs and replay). The three other families contain only R0 and H-LL and are reported
descriptively, never as evidence of a routing difference. Also reported: number of favourable
checkpoints, between-checkpoint SD of Delta_k, per-checkpoint ineligible-pick and fallback rate,
per-checkpoint `paired_comparison` results.

**Exploratory analyses (never change the confirmatory family or any pass rule).**

* *p99 log-ratio sensitivity (C6, D5):* for each p99 contrast, L_k = mean over the 20 seeds of
  log(p99_A / p99_B) per checkpoint; report the mean, a two-sided 95 % hierarchical-bootstrap
  interval and an exploratory sign-flip p-value, with log(1.10) shown as the descriptive
  counterpart of the +10 % margin.
* *Conditional fallback analysis (C4):* the effect restricted to checkpoints with at least one
  ineligible original policy pick in the paired episodes of that contrast, reported with the number
  of included checkpoints, plus per-checkpoint ineligible-pick and fallback rates. It is conditional
  and exploratory and does not replace the all-checkpoint primary result.

Margins:

| Kind | Metric | Margin | Role |
|---|---|---|---|
| Minimum practically significant | success_rate | +0.5 pp | point-estimate criterion for H1s, H1t, H2 (D3) |
| | latency_p99_s | -10 % relative | exploratory reporting |
| | timeout_rate | -20 % relative | secondary |
| Non-inferiority | success_rate | -0.5 pp | H3 |
| | latency_p99_s | +10 % relative | H1s, H1t, H3 (D4) |
| Harm (secondary guards) | cost_total | +2 % | H1s, H1t |
| | latency_p50_s | +5 % | H1s, H1t |
| | latency_p95_s | +10 % | H1s, H1t |
| | quality_degradation_mean | +0.005 absolute | H1s, H1t, H2, H3, H4 (C7) |

A harm is flagged when the point estimate exceeds the margin and the two-sided 95 % hierarchical
CI excludes 0 in the harmful direction. Harm guards can only make acceptance harder; they are
not part of the Holm family.

## 12. Frozen reference artifacts

Computed 2026-12-17; the follow-up never writes to these directories.

| File | sha256 |
|---|---|
| `configs/experiments/masked_routing_holdout.yaml` | `8093ed3c2f244a63b6689bea8d7b1de5d38d031b1b0a3aff730aaf33f892c5e9` |
| `raw/masked_routing_holdout/episodes.jsonl` (17,431,508 B) | `eff46cbbd47ff8fc0e3653cfb48c6485037fd6ea3250f39a351ff9572a30ad15` |
| first 288 records (7,605,277 B) | `1cc8c5382c4c56a526810a5e29d2e66618babb52f8d1fe902d811fcab424c267` |
| `raw/masked_routing_holdout/manifest.json` | `10a2f63c16855f3815fc91455552e6eeec10e308d2c5de7bea5061c9af045fc8` |
| `raw/.../config/experiment.yaml` | `06586e01b95af1d8eeb5e1312850d5386d8a9fcbd2c016cc872de220dd84844a` |
| `raw/.../config/scenarios/delayed_provisioning.yaml` | `e432564f6458b318bc010f9e953249d89851d10a29465bdb7f15a643aa243955` |
| `raw/.../config/scenarios/normal_nonstationary.yaml` | `36d34c7bf2ae348430f22da9cebbb06dfc5e6b87612d35dda5789e37b3b611f0` |
| `raw/.../config/scenarios/traffic_burst.yaml` | `bc1de35151dc240aa9dbddb24f7288b7a71e7599ea8ea3925899e4b2bc97c655` |
| `raw/.../config/scenarios/worker_failures.yaml` | `a651b175e6953c6f8ed09412dcc7b7d745f74fd56ae1370d49357222ab39bab8` |
| `aggregated/.../comparisons.csv` | `041e24597a46d69723ab9843d8eedb9f5f03c80408a303fcd7fca485272f8fcb` |
| `aggregated/.../episodes.csv` | `79e84ed1ae4e3ef77c4f7b7463b67a607a62a0f06bdbbd4c6cff75bcb14ae016` |
| `aggregated/.../pareto.csv` | `b2728bf203a5ff1fcbc349824386f847909ab61c18f694d5ea624c2bc94d2bc1` |
| `aggregated/.../summary.csv` | `ba6a3c46e7d443496957bd51991a38d89d4a0dc1dbb70cd506aac11400a21760` |
| `aggregated/.../summary.json` | `186d30ff001d20b854434e351f5cd019a3fefab6ab0b8df32761d9bfd0b4e020` |
| `reports/masked_routing_holdout/report.md` | `9c0fb939c955c2e858eec79d49d0167081b5f350573dbcb613f23263b37e8958` |
| `figures/cache.png` | `3b5f3d1984fa178dddda5840c31d9a93983423556a7251723a20c020a7ac01b7` |
| `figures/cost_per_success.png` | `c17838e56d6bf7a31292287f03260078ad8267f02c012352dd6cb7954838b589` |
| `figures/cost_total.png` | `c7f55fa450dd2fa99884af5348c98c15193b58d9d718fea7dea3a0102eb65acf` |
| `figures/cpu_utilization.png` | `8e7712ec2795343be2bab100c711eefb8ade9e0bbb1f0cd78e8f2082f6fb6a91` |
| `figures/failures_recovery.png` | `832a7266ca1a75fec8fa31eadab786eab4d3ab3861d7725ea66ec7039e2d6c8e` |
| `figures/latency.png` | `e0a37913ba246f3a245e7eb86d2917fa8e10825e88bff4e9fe21ea87509f00cd` |
| `figures/memory_utilization.png` | `a2b4eb65653d4bb74bf7bf99605c0aa7893bce88eb04a12e5ba1b994d8ec5204` |
| `figures/pareto_cost_p95.png` | `edddc5280b209612ab7ebf52c47f6f48626c133ba8e447fe6358fba2946cc9f2` |
| `figures/provisioning.png` | `e75de9dfacbd1bbc52ebdf91ac2667ce86e1cb724261a86212d417dd13f0a1d2` |
| `figures/queue_backlog.png` | `d3397851b05dc4d87cae9fcf481185f7b1d2451c68b0d77b9a1c5e4b730a49b2` |
| `figures/scaling.png` | `f994c0000a37280a8e52cb420c7e2fb9a8096c34798baec30ff747cc835c929c` |
| `figures/success_rate.png` | `3b566e5a6fa36e99c21caf4b60857b8e10e92b55040011588362714fcbccc74f` |
| `figures/throughput.png` | `4657f2ad1ed05ff6cff12c83edce5b5cecd913f9d02d62cadf7daf0de0abbd24` |
| `figures/timeseries_delayed_provisioning.png` | `21606a6181d7e9d41d71c71f11b62a8b383ae23bd1097c9dde7ac97c79bd6655` |
| `figures/timeseries_normal_nonstationary.png` | `7a5de397de140ecdfe51dd874feeabd894b58a579f2637bca19676ae06c5e56a` |
| `figures/timeseries_traffic_burst.png` | `292753f26b8ad4c0885424e297b0494cd7dbfdd902b297ff68190c714e6f6b3a` |
| `figures/timeseries_worker_failures.png` | `d11e71008cd64c84de1fcca7606e1d4b4eb70e2dbb8bf3df672a9544277acee3` |
| `figures/worker_utilization.png` | `3786fa55de89ae83d440686c71fe5ac7cb518e69a86df345b2955bb619d383b7` |
| `models/candidates/routing_sim_s11.zip` | `3f239d5bc9ca63216216d082d9cba5534ed2f9bf3b74e43df321b4905c7a1745` |
| `models/candidates/routing_sim_s12.zip` | `50eb8f949c565e25e14e1d549829484208061c917bdf9fb6cee5e0dc0f66ae26` |
| `models/candidates/routing_sim_s13.zip` | `576bbeb52546914e2875c2a8823805cb57e34f2de9ce99ffd11554a8a1f96aea` |
| `models/ppo_v2.zip` | `472df9cbbcd8bec164aa93c0f13c877252f832dae7ef3b260187bd26682e2fcf` |

## 13. Risks and limitations

* Simulator only (`cluster-sim-v1`); costs are modeled cost units. The static design has one
  worker per pool, so a single crash empties a pool: an extreme regime that limits external
  validity.
* One training recipe: checkpoint diversity covers seeds, not algorithms or hyperparameters.
* The non-worker-failure families cannot show routing differences by construction; their results
  are identity checks, not null findings.
* Action replay holds intended actions, not topology, and can create empty pools; interpretation
  depends on the D2 check, and even then H4 is only a sensitivity comparison.
* Instrumentation changes fingerprinted simulator files; G0 regression is mandatory.
* R3 is one pre-specified configuration-informed order; H2 does not establish value beyond every
  possible static order.
* The sign-flip test assumes symmetry at the H0 boundary, weakest for rho_k; percentile bootstrap
  bounds over 16 checkpoints may be somewhat too narrow (the pass rule also requires the exact
  test).
* H3.p99_ni power is not established (section 8.4).
* Checkpoints without ineligible picks give exact zero effects and dilute the population-average
  effect; the conditional analysis is exploratory only.
* Effects at new checkpoints may be smaller than s13's (best of three).
* Tight machine resources: 7.4 GB free disk and about 1-2 GB available RAM; the prior holdout was
  interrupted once by a full disk.
* The `dummy` training-time penalty is not measured; s11-s13 (`subproc`) and the confirmatory set
  (`dummy`) differ in vec-env mode, which is acceptable because they are never pooled.

## 14. Go / no-go gates and acceptance

| Gate | Requirement |
|---|---|
| G0 instrumentation (before training) | Unit tests: R1 == R0 whenever the original pick is eligible; R1, R2 and R3 == R0 whenever all pools are eligible; near-tie logits routed by logits. Regression (separate root): 64 episodes over all four families, all 70 metrics bit-identical to frozen records. R0 self-replay bit-identical (10 episodes, dev seeds, s12 and s13). |
| G1 training | 16 valid confirmatory checkpoints (`dummy`); hashes frozen by amendment before any evaluation. |
| G2 development | 400 episodes complete, 0 errors, manipulation checks computable, no tuning against the holdout; R1, R2 and R3 bit-identical to R0 (all metrics and decision hash) in the three non-worker-failure families for both development checkpoints. |
| G3 holdout segments | Each segment complete with a manifest; every threshold episode has 600 topology snapshots; guards never triggered mid-record; any non-worker-failure episode with an ineligible pick or fewer than three eligible pools stops the run for review. |
| Optional D11, D12 | Run only after separate execution authorization, each in its own results root. |

The reduced matrix does not remove the need for identity verification in the three other
families: G0 (regression and unit tests), G2 (full development matrix) and G3 (structural check
on every R0 holdout episode) provide it.

Acceptance (every listed test must pass under the pass rule in section 11). This table carries
exactly the strings of `acceptance` in the registration; lists are joined with "; " and an empty
list is "none".

| Hypothesis | Required tests | Required conditions | Separate confirmatory claims | Reported only | Interpretation requires |
|---|---|---|---|---|---|
| H1s | H1s.success_sup; H1s.p99_ni | point estimate of the success-rate effect >= +0.005 (D3); one-sided 97.5 % hierarchical-bootstrap lower bound of the success-rate effect > 0 (D3); at least 13 of 16 checkpoints favourable (Delta_k > 0 for success_rate); no harm flag on cost_total, latency_p50_s, latency_p95_s or quality_degradation_mean | none | p99 superiority of R1 over R0 (exploratory, never confirmatory) | none |
| H1t | H1t.success_sup; H1t.p99_ni | point estimate of the success-rate effect >= +0.005 (D3); one-sided 97.5 % hierarchical-bootstrap lower bound of the success-rate effect > 0 (D3); at least 13 of 16 checkpoints favourable (Delta_k > 0 for success_rate); no harm flag on cost_total, latency_p50_s, latency_p95_s or quality_degradation_mean | none | p99 superiority of R1 over R0 (exploratory, never confirmatory) | none |
| H2 | H2.success_sup | point estimate of the success-rate effect >= +0.005 (D3); one-sided 97.5 % hierarchical-bootstrap lower bound of the success-rate effect > 0 (D3); no harm flag on quality_degradation_mean | H2.p99_sup | none | none |
| H3 | H3.success_ni; H3.p99_ni | no harm flag on quality_degradation_mean | none | none | none |
| H4 | H4.success_sup | no harm flag on quality_degradation_mean | H4.p99_sup | none | direct-effect interpretation only if the D2 post-divergence topology check passes, and then only as an action-controlled sensitivity comparison |

Outcomes (C2) are accepted, not accepted or inconclusive; "not accepted" never establishes that
the comparator is superior or that the effect is zero. Separate confirmatory claims (H2.p99_sup,
H4.p99_sup) are tested in the Holm family and reported independently of whether the hypothesis is
accepted.

| Hypothesis | Not accepted if | Otherwise |
|---|---|---|
| H1s | one-sided 97.5 % lower bound of the success-rate effect <= 0, or 5 or more of 16 checkpoints with Delta_k < 0 for success_rate | inconclusive (neither accepted nor not accepted) |
| H1t | one-sided 97.5 % lower bound of the success-rate effect <= 0, or 5 or more of 16 checkpoints with Delta_k < 0 for success_rate | inconclusive (neither accepted nor not accepted) |
| H2 | any required test or condition is not met | not accepted means superiority over R3 is not established; it does not show that R3 is equivalent or superior |
| H3 | any required test or condition is not met | not accepted means non-inferiority to R2 is not established; it does not establish that R2 is superior |
| H4 | any required test or condition is not met | not accepted means a routing benefit under replayed capacity actions is not established |

Interpretation map:

| Reading | Condition |
|---|---|
| evidence_vs_uniform_random_fallback | H1s accepted (static, direct routing effect) and/or H1t accepted (natural threshold, total effect) |
| evidence_vs_configuration_informed_priority | H2 accepted |
| non_inferiority_to_load_aware_baseline | H3 accepted |
| policy_ranking_adds_value | H2 accepted AND H3 accepted (success superiority over R3; success and p99 non-inferiority to R2) |
| random_fallback_gain_without_priority_advantage | H1s accepted and H2 not accepted: a gain over uniform random fallback is established, but no advantage over the configuration-informed static priority is established |
| non_inferiority_not_established | H3 not accepted: non-inferiority to R2 is not established; any statement that R2 is better than R1 is exploratory only |
| action_controlled_sensitivity | H4 accepted AND D2 topology check passed: a routing benefit with capacity actions held at R0's values (action-controlled sensitivity comparison, not a formal decomposition) |
| consistent_with_scaling_contribution | H1t accepted, H4 not accepted, D2 topology check passed: consistent with part of the threshold effect operating through scaling (heuristic only) |
| not_interpretable | D2 topology check failed: H4 is reported but receives no direct-effect interpretation |

## 15. Roadmap (each phase needs separate approval)

1. **Phase 0 (this document):** registration and design; signed off 2026-12-23 (version 1.0).
2. **Phase 1 (authorized 2026-12-23):** new routers (`ppo_rank`, `ppo_ll`, `ppo_fixed`), split fallback
   counters, decision sidecar and hash, topology snapshots and divergence detection, replay runner,
   run-start manifest, unit tests; executable configs generated from the registration. No runs.
3. **Phase 2:** G0 verification in a separate results root.
4. **Phase 3:** training of the 16 confirmatory checkpoints (`dummy`); freeze hashes by amendment.
5. **Phase 4:** development (seeds 8000-8004).
6. **Phase 5:** holdout (9000-9019), primary then exploratory, in segments with guards; optional
   D11 and D12 only with separate execution authorization.
7. **Phase 6:** registered analysis, reported in full whatever the outcome; report and review.

## 16. Decision register and approved design changes

Decisions D1-D13 were made by the user on 2026-12-17. The ID, decision, status and resolution
text below are identical to `decisions` in the registration; any difference is a defect. The
registration was signed off on 2026-12-23 (version 1.0) and Phase 1 is authorized.

| ID | Decision | Status | Resolution |
|---|---|---|---|
| D1 | R3 priority order | APPROVED BY USER — DRAFT 0.4 | [gpu, quantized, cpu]. R3 is a pre-specified configuration-informed static priority baseline, not a generic deterministic fallback. Service time is base_service_s + complexity_service_s x complexity, so at mean complexity 0.5 the nominal capacity of each pool under static capacity (one worker per pool) is gpu 40, quantized 40 and cpu 22.9 requests/s, excluding model-load time. GPU and quantized are tied on throughput; GPU is placed first for its lower per-request service time (0.10 s versus 0.15 s) and zero quality degradation (quantized 0.05), and CPU is last as the slowest pool. Superseded: the draft 0.3 figures of 80 / 60 / 26.7 requests/s ignored complexity-dependent service time. Alternatives considered: pool index [cpu, gpu, quantized]; descending slots [cpu, quantized, gpu]; ascending cost per second [cpu, quantized, gpu]; quality-preserving [gpu, cpu, quantized]. |
| D2 | Topology agreement | APPROVED BY USER — DRAFT 0.4 | Count-level worker-state representation plus the 3-bit eligible-pool mask, snapshot after failures and lifecycle updates and before capacity actions at each decision tick t = 0..599. Primary: post-divergence agreement for each R1 action-replay episode and its R0 natural-threshold source, over ticks t_div..599, where t_div is the first decision tick at or after the first routing decision at which the two select different pools; a pair without routing divergence is assigned 100 % and counted separately. Primary threshold: median post-divergence agreement >= 90 % over the 320 R1 action-replay worker_failures episodes. Secondary: whole-episode 600-tick agreement, percentage of episodes below 90 %, identity-level agreement and replay-created empty-pool events. Missing snapshots count as disagreement and are never dropped. H4 receives a direct-effect interpretation only if the check passes, and then only as an action-controlled sensitivity comparison, not a formal decomposition of direct and mediated effects. |
| D3 | Success-rate practical-significance criterion | APPROVED BY USER — DRAFT 0.4 | For H1s, H1t and H2: the registered success_sup test must pass its Holm-adjusted criterion, the point estimate of the success-rate effect must be >= +0.005 absolute (+0.5 percentage points), and the one-sided 97.5 % hierarchical-bootstrap lower bound must be > 0; the lower bound is not required to reach +0.005. This requires a practically meaningful point estimate and statistical evidence of a positive effect without requiring the whole interval to lie above the threshold. All 16 checkpoints stay in the population, including any without ineligible picks. |
| D4 | p99 non-inferiority margin | APPROVED BY USER — DRAFT 0.4 | +10 % relative to the comparator's mean p99 latency, per checkpoint (rho_k), for H1s.p99_ni, H1t.p99_ni and H3.p99_ni; direction and margin unchanged. Limitation: the power of H3.p99_ni is not established because the mean and spread of rho_k are unknown; plan section 8.4 gives a sensitivity table. |
| D5 | Statistical convention | APPROVED BY USER — DRAFT 0.4 | Exact one-sided sign-flip tests over all 2^16 = 65,536 sign patterns (smallest attainable p = 1/65,536), one-sided alpha 0.025, Holm correction across exactly the ten confirmatory p-values, one-sided familywise error rate 0.025. The two-sided 0.05 equivalence is an explanatory convention, not a second multiplicity family. Exploratory only: p99 log-ratio sensitivity analysis log(p99_A / p99_B), which changes no pass rule and adds no confirmatory test. |
| D6 | Confirmatory checkpoint count | APPROVED BY USER — DRAFT 0.4 | K = 16 newly trained independent confirmatory checkpoints with training seeds 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152 and 160, and reserve seeds 168 and 176; seed S uses vec-env seeds S..S+7. Consistency rules keep the K = 10 proportions: acceptance needs at least 13 of 16 checkpoints favourable (ceil(0.8 x 16)); an H1 hypothesis is not accepted if 5 or more of 16 have a negative effect (ceil(0.3 x 16)). s11-s13 are never pooled with this set. |
| D7 | Training vector-environment mode | APPROVED BY USER — DRAFT 0.4 | dummy for all 16 confirmatory checkpoints (rl/train_sim.py --vec dummy, supported by the existing code). Rationale: RAM safety with about 1-2 GB available and one consistent training mode across the confirmatory set; matching the subproc mode of s11-s13 is not required because they are never pooled. The training-time penalty is an unmeasured estimate (1x to 4x the measured subproc time). No retraining comparability experiment is planned. |
| D8 | Full decision-dump subset | APPROVED BY USER — DRAFT 0.4 | worker_failures only, evaluation seed 9000, 11 episodes per checkpoint (R0, R1, R2 and R3 static; R0, R1, R2 and R3 natural threshold; R1, R2 and R3 action replay) for all 19 checkpoints (16 confirmatory plus s11, s12 and s13): 19 x 11 = 209 episodes, about 216 MB uncompressed. The three other families are excluded because their arms are identical by construction, which the per-episode decision hash verifies. |
| D9 | Action-replay scope | APPROVED BY USER — DRAFT 0.4 | worker_failures only. Structural rationale: outside worker_failures every pool always has at least one healthy ACTIVE worker (one initial ACTIVE worker per pool, no crash, stall or random-crash events, heartbeats every 5 s against a 15 s timeout, the static scaler never terminates and the threshold scaler terminates only above min_workers = 1), so no ineligible pick can occur and R1, R2 and R3 cannot differ from R0. Replay is never expanded automatically. |
| D10 | Action replay for exploratory checkpoints | APPROVED BY USER — DRAFT 0.4 | Include threshold action replay for s11, s12 and s13: under the Option M matrix 340 episodes per checkpoint with replay and 280 without, i.e. 60 replay episodes per checkpoint and 180 in total; exploratory holdout 3 x 340 = 1,020 episodes. |
| D11 | Optional retroactive R1 check | APPROVED BY USER — DRAFT 0.4 | Approved optional activity: 160 R1 episodes (2 capacity settings x 4 families x 20 seeds) on the frozen holdout seeds 7000-7019 in a separate results root, compared with the frozen ppo_masked records; it must not modify the frozen holdout. Inclusion in the plan does not authorize execution. |
| D12 | Optional holdout R0 self-replay | APPROVED BY USER — DRAFT 0.4 | Approved optional activity: 320 R0 self-replay episodes (16 confirmatory checkpoints x 20 worker_failures holdout seeds) in a separate results root, outside the mandatory matrix and the frozen holdout. Inclusion in the plan does not authorize execution. |
| D13 | Optional development R0 natural-threshold screening | REJECTED BY USER — DRAFT 0.4 | Rejected; its 180 episodes are removed from the optional workload and no replacement activity is added. The code and configuration audit (D9) shows that the other three families cannot produce an ineligible pool under the current simulator setup, so the screening has no purpose for its stated objective. |

Approved design changes (identical to `approved_design_changes` in the registration):

| ID | Change | Status | Resolution |
|---|---|---|---|
| C1 | Option M evaluation matrix | APPROVED BY USER — DRAFT 0.4 | R0 in all four families under static and natural threshold capacity; R1, R2 and R3 in worker_failures only (static, natural threshold and action replay); H-LL unchanged; development (400) and G0 (74) unchanged. 340 episodes per checkpoint. The three other families provide structural and identity verification, not independent evidence of a routing benefit. |
| C2 | Hypothesis outcome categories and interpretation map | APPROVED BY USER — DRAFT 0.4 | Outcomes are accepted, not accepted or inconclusive; not accepted never establishes that the comparator is superior. R3 is described as a configuration-informed static priority baseline. Policy ranking adds value only if H2 and H3 are both accepted. |
| C4 | Checkpoints without ineligible picks | APPROVED BY USER — DRAFT 0.4 | All 16 checkpoints stay in the primary population. Exploratory only: per-checkpoint ineligible-pick and fallback rates and the effect restricted to checkpoints with at least one ineligible original policy pick. |
| C6 | p99 log-ratio sensitivity | APPROVED BY USER — DRAFT 0.4 | Exploratory analysis of log(p99_A / p99_B); it does not change the p99 non-inferiority pass rule. |
| C7 | Quality-degradation harm guard | APPROVED BY USER — DRAFT 0.4 | The registered quality_degradation_mean guard (+0.005 absolute, harm_flag_rule unchanged) applies to H2, H3 and H4 as well as H1s and H1t; harm guards remain secondary safeguards, not confirmatory tests. |
| F3 | R3 throughput rationale | APPROVED BY USER — DRAFT 0.4 | Capacities recomputed with complexity-dependent service time (gpu 40, quantized 40, cpu 22.9 requests/s at mean complexity 0.5, one worker per pool); GPU precedes quantized for latency and quality, not throughput. |

Open items for final registration sign-off (identical to `final_signoff_open_items`):

* resolved 2026-12-23: the registration is signed off and Phase 1 is authorized
* resolved 2026-12-23: the masked-routing code it depends on (evaluation/runner.py, tests/test_runner.py, rl/masked_router.py, rl/decision_log.py and their tests), the diagnostics and the masked-routing results are committed (e1d04a2, 4fa4628, 65c0b66); the remaining local-only files are gitignored, so run-start provenance can record a clean tree
* carried as a limitation: the power of H3.p99_ni is not established (plan section 8.4)
* carried as a limitation: dummy vec-env training time and RAM use are estimates, not measurements (D7, plan section 9)
* carried as a step: the 16 checkpoint hashes are frozen by amendment only after training (G1)
