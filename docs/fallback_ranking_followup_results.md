# Eligible-pool fallback follow-up: results (Phase 1)

Registration: [`fallback_ranking_followup_registration.yaml`](fallback_ranking_followup_registration.yaml)
version 1.0 (signed off 2026-12-23) with amendments A1 (checkpoint hashes) and A2 (implementation
notes). Design: [`fallback_ranking_followup_plan.md`](fallback_ranking_followup_plan.md). The
registration governs; this document only reports. All analyses were produced by the registered
driver `evaluation/followup_analysis.py` (exact sign-flip test over 2^16 patterns, hierarchical
bootstrap with 10,000 resamples, `default_rng(0)`, Holm over the 10 confirmatory tests at one-sided
alpha 0.025).

Generated reports:

* confirmatory: [`benchmarks/results/followup/reports/fallback_followup_holdout/analysis.md`](../benchmarks/results/followup/reports/fallback_followup_holdout/analysis.md) (and `analysis.json`)
* exploratory checkpoints s11-s13: [`benchmarks/results/followup/reports/fallback_followup_exploratory/analysis.md`](../benchmarks/results/followup/reports/fallback_followup_exploratory/analysis.md)
* D11 and D12: [`benchmarks/results/followup/reports/fallback_followup_optional/optional_checks.json`](../benchmarks/results/followup/reports/fallback_followup_optional/optional_checks.json) (`scripts/check_followup_optional.py`)
* gates: `benchmarks/results/followup_g0/reports/g0_gate.json`, `benchmarks/results/followup/reports/fallback_followup_dev/g2_gate.json`

## 1. Execution summary

| Phase | Result |
|---|---|
| G0 instrumentation | passed: 64/64 regression episodes identical to the frozen masked-routing holdout in every scientific field; 10/10 R0 self-replays identical (600 snapshots, 100 % topology agreement); simulator unchanged |
| G1 training | passed: 16/16 confirmatory checkpoints (seeds 40-160, step 8) trained on the first attempt and validated; hashes frozen by amendment A1 |
| G2 development | passed: 400 episodes, 0 errors, non-worker-failure identity 180/180 |
| G3 holdout | 5,600/5,600 episodes, 5,600 unique keys, 0 errors, no structural stop |
| Exploratory (s11-s13) | 1,020/1,020 episodes, 0 errors, no structural stop |
| D11 retroactive R1 check | 160/160 episodes, 0 errors |
| D12 holdout R0 self-replay | 640/640 episodes (320 re-run sources + 320 self-replays), 0 errors |

Raw records stay git-ignored (append-only JSONL plus per-episode sidecars). sha256 of the raw
`episodes.jsonl` files at analysis time:

| experiment | records | sha256 |
|---|---|---|
| fallback_followup_holdout | 5,600 | `56214418a9b54e302f0100bec4b53ab4b260a8ecb897e4edbc799f45aa2f88ac` |
| fallback_followup_exploratory | 1,020 | `c4c26528fc96c66ce648db3e6970a4b02f6d0e2ef504f8a3894650458ccecfb0` |
| fallback_followup_retroactive | 160 | `e52ad7226517b5374c17cc82f35256ff204e1589dd0d535f94dbf2a98332557b` |
| fallback_followup_selfreplay | 640 | `3d19222195a5f61fea23827f45a69a522a840ceabfc223947291e68df18f2777` |

## 2. Confirmatory results (holdout, K = 16, 20 seeds per checkpoint, `worker_failures`)

| test | estimate | one-sided 97.5 % bound | p (exact) | p (Holm) | favourable / unfavourable | passed |
|---|---|---|---|---|---|---|
| H1s.success_sup (R1 vs R0, static) | Delta +0.0078 | +0.00056 | 0.0306 | 0.1174 | 10 / 6 | no |
| H1s.p99_ni | rho -0.210 | -0.096 | 6.1e-05 | 0.00055 | 13 / 3 | yes |
| H1t.success_sup (R1 vs R0, threshold) | Delta +0.0069 | +0.0015 | 0.0147 | 0.0880 | 11 / 5 | no |
| H1t.p99_ni | rho -0.214 | -0.0035 | 0.0045 | 0.0318 | 11 / 5 | no |
| H2.success_sup (R1 vs R3, static) | Delta +0.0165 | +0.0097 | 1.5e-05 | 0.00015 | 16 / 0 | **yes** |
| H2.p99_sup | Delta +0.497 s | +0.899 s | 0.986 | 0.986 | 2 / 14 | no |
| H3.success_ni (R1 vs R2, static; margin -0.005) | Delta -0.0014 | -0.0085 | 0.179 | 0.358 | 8 / 8 | no |
| H3.p99_ni | rho -0.160 | -0.019 | 0.0010 | 0.0082 | 12 / 4 | yes |
| H4.success_sup (R1 replay vs R0 threshold) | Delta +0.0069 | +0.0015 | 0.0147 | 0.0880 | 11 / 5 | no |
| H4.p99_sup | Delta -0.539 s | -0.009 s | 0.0294 | 0.1174 | 11 / 5 | no |

Outcomes under the registered acceptance rules and the C2 outcome categories:

| hypothesis | outcome | reason |
|---|---|---|
| H1s | **not accepted** | H1s.success_sup fails after Holm; 6 of 16 checkpoints have Delta_k < 0 (>= 5 triggers "not accepted") |
| H1t | **not accepted** | H1t.success_sup and H1t.p99_ni fail after Holm; 5 of 16 checkpoints have Delta_k < 0 |
| H2 | **accepted** | H2.success_sup passes; point estimate +0.0165 >= +0.005 and lower bound +0.0097 > 0 (D3); no quality-degradation harm flag |
| H3 | **not accepted** | H3.success_ni fails (lower bound -0.0085 below the -0.005 margin); H3.p99_ni passes |
| H4 | **not accepted** | H4.success_sup fails after Holm |

Separate confirmatory claims: H2.p99_sup not passed (R1's p99 is higher than R3's in 14 of 16
checkpoints); H4.p99_sup not passed.

Harm guards: no flag on any hypothesis (largest point estimate: H1t latency_p95 rho +0.073, margin +0.10;
cost_total unchanged in static and -0.6 %
in threshold). D2 topology manipulation check: **passed**, median post-divergence agreement
100 % over the 320 R1 action-replay episodes, no missing snapshots, no replay-created empty-pool
ticks.

Registered interpretation map:

* evidence_vs_configuration_informed_priority: **yes** (H2 accepted).
* evidence_vs_uniform_random_fallback: no (neither H1s nor H1t accepted).
* non_inferiority_to_load_aware_baseline: no.
* non_inferiority_not_established: **yes** (H3 not accepted; any statement that R2 is better than
  R1 is exploratory only).
* policy_ranking_adds_value: no (requires H2 and H3).
* random_fallback_gain_without_priority_advantage, action_controlled_sensitivity,
  consistent_with_scaling_contribution, not_interpretable: no.

"Not accepted" does not establish that the comparator is superior or that the effect is zero.

### Plain-language reading

Across 16 independently trained checkpoints, ranking eligible pools by the policy's logits (R1)
yields a higher success rate than the configuration-informed fixed priority gpu > quantized > cpu
(R3), consistently (16/16 checkpoints, +1.65 pp), but R3 has the lower p99 latency. Against the
simulator's uniform random fallback (R0), R1's success-rate estimates are positive
(+0.78 pp static, +0.69 pp threshold) and p99 is lower, but the gain is not consistent enough
across checkpoints (10-11 of 16 favourable) to pass the registered rules. Non-inferiority of R1 to
the least-loaded eligible fallback (R2) on success rate is not established.

## 3. Descriptive cell means (holdout, `worker_failures`, 320 episodes per cell)

| arm | capacity | success_rate | latency_p99_s | latency_p95_s | cost_total |
|---|---|---|---|---|---|
| R0 uniform random | static | 0.9320 | 3.670 | 0.908 | 70.2 |
| R1 policy rank | static | 0.9398 | 2.904 | 0.925 | 70.2 |
| R2 least loaded | static | 0.9412 | 3.490 | 0.986 | 70.2 |
| R3 fixed priority | static | 0.9234 | 2.407 | 0.884 | 70.2 |
| R0 | threshold | 0.9446 | 2.554 | 0.281 | 158.7 |
| R1 | threshold | 0.9515 | 2.010 | 0.297 | 157.8 |
| R2 | threshold | 0.9521 | 2.812 | 0.308 | 158.5 |
| R3 | threshold | 0.9399 | 1.120 | 0.272 | 158.8 |
| R1 | replay of R0 actions | 0.9515 | 2.015 | 0.298 | 158.7 |
| R2 | replay | 0.9521 | 2.812 | 0.308 | 158.7 |
| R3 | replay | 0.9399 | 1.137 | 0.272 | 158.7 |

H_LL (least-loaded heuristic, 20 episodes per capacity setting): static 0.9159 / p99 4.291 s;
threshold 0.9651 / p99 3.804 s. Secondary contrasts (Holm within metric, two-sided, exploratory):
R2 beats R0 on success in both capacity settings (16/16 and 15/16 checkpoints); R3 has a lower success rate than R0, R1
and R2 but the lowest (best) p99 of all arms. Natural threshold and R0-action replay give nearly
identical results for every arm, consistent with the 100 % topology agreement: in this simulator the
threshold scaler's actions are essentially unaffected by the fallback rule.

## 4. Exploratory checkpoints s11-s13 (K = 3, descriptive only)

All ten effects point in the registered direction with larger magnitudes than in the
confirmatory population: R1 vs R0 success +3.37 pp static / +2.69 pp threshold, p99 rho -0.57 /
-0.56; R1 vs R3 success +4.89 pp; R1 vs R2 success +1.00 pp, p99 rho -0.37. With K = 3 the smallest
attainable exact one-sided p is 0.125, so no test can pass and H1s/H1t are "inconclusive" by
construction. Because s13 was selected from s11-s13 for the original masked-routing study and these
three checkpoints predate the registered population, the larger effects are consistent with the original
estimate being optimistic relative to the population of independently trained checkpoints.

## 5. Optional activities

* **D11 (retroactive R1 check):** all 160 R1 episodes on s13 and the frozen holdout seeds
  7000-7019 are identical to the frozen `ppo_masked` records in metrics, counters, time series and
  events, including the 39 episodes where the original pick was ineligible; 0 rank discrepancies
  (argmax(logits) vs argmax(softmax(logits))). The published masked-routing holdout was not
  affected by the numerical question.
* **D12 (holdout R0 self-replay):** 320/320 self-replays identical to their R0 threshold sources
  (metrics, counters, time series, events, decision stream, action sequence, 600 snapshots, 100 %
  topology agreement), and 320/320 re-run sources identical to the holdout's R0 threshold records.

## 6. Deviations and execution notes

* **D11/D12 results root.** The registration asks for D11 and D12 each in their own separate
  `--results-root`. They were run in the main follow-up root `benchmarks/results/followup` under
  their own experiment directories (`fallback_followup_retroactive`, `fallback_followup_selfreplay`).
  No file is shared with the holdout or exploratory experiments, episode keys are distinct, and the
  frozen masked-routing holdout (`benchmarks/results/raw/masked_routing_holdout`) was only read.
  This is a procedural deviation with no effect on any record or analysis.
* **Interrupted segments.** The holdout ran in 49 segments with 49 distinct completed run_ids; three
  segment runs were stopped externally (Claude Code's low-memory reaper, PC sleep) and resumed by
  episode key, and four segment starts were blocked by the registered 1.5 GB RAM start guard and
  retried later (all logged in `segments.jsonl`). Raw records were verified after every stop: every
  line parses, the file ends on a complete record, and no episode key is duplicated.
* **Guard relaunch.** To clear the RAM start guard, a blocked runner was relaunched as a fresh
  process (releasing memory held between segments). The guard thresholds (3 GB disk and 1.5 GB RAM
  at start, 1.5 GB disk stop, workers = 1) were not changed.
* **Accidental raw commit.** The G2 development raw records were committed once in `7160ea7`
  because of a wrong ignore pattern and untracked in `8ff0fb3`; history was not rewritten.
* The first version of the analysis driver omitted the registered reading
  `non_inferiority_not_established`. It was added afterwards and both analyses were regenerated;
  the only change in the reports is that one added line (every test, estimate and verdict is
  unchanged).

## 7. Limitations

* H3 p99 power and the dummy-training compute estimates were carried as registered limitations.
* All results are from the cluster-sim-v1 simulator; the fallback only matters in
  `worker_failures`, where ineligible original picks occur (about 1-10 % of routing decisions per
  checkpoint).
* R3's p99 advantage and R1's success advantage over R3 indicate a success/latency trade-off
  between fallback rules; the confirmatory family does not rank them on a combined criterion.
