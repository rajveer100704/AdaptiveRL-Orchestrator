# Fallback-ranking follow-up: exploratory analysis

Registration version 1.0. Records: `benchmarks\results\followup\raw\fallback_followup_exploratory\episodes.jsonl`. Checkpoints (K = 3): routing_s11, routing_s12, routing_s13. Seeds per checkpoint: 20. Bootstrap resamples: 10000.

**All results in this report are exploratory** (not the confirmatory checkpoint population).

## Confirmatory tests (one-sided, Holm over 10, alpha 0.025)

| test | statistic | boundary | estimate | one-sided 97.5 % bound | p (exact) | p (Holm) | favourable | unfavourable | passed |
|---|---|---|---|---|---|---|---|---|---|
| H1s.success_sup | delta (>) | +0 | 0.0337 | 0.0288 | 0.1250 | 1.0000 | 3 | 0 | no |
| H1s.p99_ni | rho (<) | +0.1 | -0.5712 | -0.4373 | 0.1250 | 1.0000 | 3 | 0 | no |
| H1t.success_sup | delta (>) | +0 | 0.0269 | 0.0230 | 0.1250 | 1.0000 | 3 | 0 | no |
| H1t.p99_ni | rho (<) | +0.1 | -0.5620 | -0.4304 | 0.1250 | 1.0000 | 3 | 0 | no |
| H2.success_sup | delta (>) | +0 | 0.0489 | 0.0452 | 0.1250 | 1.0000 | 3 | 0 | no |
| H2.p99_sup | delta (<) | +0 | -0.3432 | 0.5316 | 0.2500 | 1.0000 | 2 | 1 | no |
| H3.success_ni | delta (>) | -0.005 | 0.0100 | 0.0047 | 0.1250 | 1.0000 | 3 | 0 | no |
| H3.p99_ni | rho (<) | +0.1 | -0.3711 | -0.1616 | 0.1250 | 1.0000 | 3 | 0 | no |
| H4.success_sup | delta (>) | +0 | 0.0271 | 0.0232 | 0.1250 | 1.0000 | 3 | 0 | no |
| H4.p99_sup | delta (<) | +0 | -1.4560 | -1.0922 | 0.1250 | 1.0000 | 3 | 0 | no |

Delta is A - B in absolute units; rho is Delta divided by the comparator mean; favourable means in the direction of H1 relative to 0.

## Acceptance

| hypothesis | verdict | unmet conditions |
|---|---|---|
| H1s | **inconclusive** | test H1s.success_sup passed; test H1s.p99_ni passed; >= 13 of 16 checkpoints favourable |
| H1t | **inconclusive** | test H1t.success_sup passed; test H1t.p99_ni passed; >= 13 of 16 checkpoints favourable; no harm flag |
| H2 | **not accepted** | test H2.success_sup passed |
| H3 | **not accepted** | test H3.success_ni passed; test H3.p99_ni passed |
| H4 | **not accepted** | test H4.success_sup passed |

Separate confirmatory claim H2.p99_sup: not passed.

Separate confirmatory claim H4.p99_sup: not passed.

H4 interpretation: action-controlled sensitivity comparison (D2 topology check passed).

Registered interpretation flags:

* evidence_vs_uniform_random_fallback: no
* evidence_vs_configuration_informed_priority: no
* non_inferiority_to_load_aware_baseline: no
* policy_ranking_adds_value: no
* random_fallback_gain_without_priority_advantage: no
* non_inferiority_not_established: yes
* action_controlled_sensitivity: no
* consistent_with_scaling_contribution: no
* not_interpretable_H4: no

## Harm guards

| hypothesis | metric | statistic | estimate | 95 % CI | margin | flag |
|---|---|---|---|---|---|---|
| H1s | cost_total | rho | 0.0000 | [0.0000, 0.0000] | +0.02 | no |
| H1s | latency_p50_s | rho | 0.0336 | [0.0259, 0.0407] | +0.05 | no |
| H1s | latency_p95_s | rho | -0.1321 | [-0.2260, -0.0005559] | +0.1 | no |
| H1s | quality_degradation_mean | delta | 0.0017 | [0.0015, 0.0020] | +0.005 | no |
| H1t | cost_total | rho | -0.0173 | [-0.0407, 0.0045] | +0.02 | no |
| H1t | latency_p50_s | rho | 0.0122 | [0.0102, 0.0144] | +0.05 | no |
| H1t | latency_p95_s | rho | 0.2817 | [0.0930, 0.5034] | +0.1 | HARM |
| H1t | quality_degradation_mean | delta | 0.0014 | [0.0012, 0.0016] | +0.005 | no |
| H2 | quality_degradation_mean | delta | 0.0023 | [0.0020, 0.0026] | +0.005 | no |
| H3 | quality_degradation_mean | delta | 0.0005217 | [0.000245, 0.0008081] | +0.005 | no |
| H4 | quality_degradation_mean | delta | 0.0014 | [0.0012, 0.0016] | +0.005 | no |

## D2 topology manipulation check

* R1 replay (60 episodes): median post-divergence agreement 100.0000 %, median whole-episode 100.0000 %, below 90 % post-divergence 0.0000 %, no-divergence pairs 0, episodes with missing snapshots 0, replay-created empty-pool ticks 0; **check passed** (threshold 90 %)
* R2 replay (60 episodes): median post-divergence agreement 100.0000 %, median whole-episode 100.0000 %, below 90 % post-divergence 0.0000 %, no-divergence pairs 0, episodes with missing snapshots 0, replay-created empty-pool ticks 0
* R3 replay (60 episodes): median post-divergence agreement 100.0000 %, median whole-episode 100.0000 %, below 90 % post-divergence 0.0000 %, no-divergence pairs 0, episodes with missing snapshots 0, replay-created empty-pool ticks 0

## Secondary contrasts (worker_failures; Holm within each metric; two-sided)

### success_rate

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | 0.0337 | [0.0288, 0.0385] | 0.2500 | 1.0000 | 3/0 |
| R2_static | R0_static | 0.0237 | [0.0208, 0.0264] | 0.2500 | 1.0000 | 3/0 |
| R3_static | R0_static | -0.0152 | [-0.0183, -0.0119] | 0.2500 | 1.0000 | 0/3 |
| R2_static | R1_static | -0.0100 | [-0.0151, -0.0047] | 0.2500 | 1.0000 | 0/3 |
| R3_static | R1_static | -0.0489 | [-0.0527, -0.0452] | 0.2500 | 1.0000 | 0/3 |
| R3_static | R2_static | -0.0390 | [-0.0429, -0.0351] | 0.2500 | 1.0000 | 0/3 |
| R1_threshold | R0_threshold | 0.0269 | [0.0230, 0.0311] | 0.2500 | 1.0000 | 3/0 |
| R2_threshold | R0_threshold | 0.0183 | [0.0139, 0.0219] | 0.2500 | 1.0000 | 3/0 |
| R3_threshold | R0_threshold | -0.0104 | [-0.0127, -0.0077] | 0.2500 | 1.0000 | 0/3 |
| R2_threshold | R1_threshold | -0.0087 | [-0.0130, -0.0042] | 0.2500 | 1.0000 | 0/3 |
| R3_threshold | R1_threshold | -0.0373 | [-0.0398, -0.0345] | 0.2500 | 1.0000 | 0/3 |
| R3_threshold | R2_threshold | -0.0286 | [-0.0330, -0.0241] | 0.2500 | 1.0000 | 0/3 |
| R1_replay | R0_threshold | 0.0271 | [0.0232, 0.0313] | 0.2500 | 1.0000 | 3/0 |
| R2_replay | R0_threshold | 0.0182 | [0.0139, 0.0218] | 0.2500 | 1.0000 | 3/0 |
| R3_replay | R0_threshold | -0.0098 | [-0.0119, -0.0076] | 0.2500 | 1.0000 | 0/3 |

### latency_p99_s

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | -2.1175 | [-2.5076, -1.6280] | 0.2500 | 1.0000 | 0/3 |
| R2_static | R0_static | -1.1267 | [-1.5851, -0.6521] | 0.2500 | 1.0000 | 0/3 |
| R3_static | R0_static | -1.7743 | [-2.2232, -1.4169] | 0.2500 | 1.0000 | 0/3 |
| R2_static | R1_static | 0.9907 | [0.3875, 1.6726] | 0.2500 | 1.0000 | 3/0 |
| R3_static | R1_static | 0.3432 | [-0.5316, 0.9742] | 0.5000 | 1.0000 | 2/1 |
| R3_static | R2_static | -0.6475 | [-1.1709, -0.0548] | 0.2500 | 1.0000 | 0/3 |
| R1_threshold | R0_threshold | -1.4486 | [-1.7822, -1.0814] | 0.2500 | 1.0000 | 0/3 |
| R2_threshold | R0_threshold | -0.8040 | [-1.1826, -0.4304] | 0.2500 | 1.0000 | 0/3 |
| R3_threshold | R0_threshold | -1.7539 | [-2.0119, -1.5100] | 0.2500 | 1.0000 | 0/3 |
| R2_threshold | R1_threshold | 0.6446 | [0.3549, 0.9396] | 0.2500 | 1.0000 | 3/0 |
| R3_threshold | R1_threshold | -0.3053 | [-0.6125, -0.0365] | 0.2500 | 1.0000 | 0/3 |
| R3_threshold | R2_threshold | -0.9499 | [-1.2476, -0.6456] | 0.2500 | 1.0000 | 0/3 |
| R1_replay | R0_threshold | -1.4560 | [-1.7863, -1.0922] | 0.2500 | 1.0000 | 0/3 |
| R2_replay | R0_threshold | -0.8057 | [-1.1864, -0.4310] | 0.2500 | 1.0000 | 0/3 |
| R3_replay | R0_threshold | -1.7480 | [-2.0104, -1.4974] | 0.2500 | 1.0000 | 0/3 |

### latency_p95_s

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | -0.0899 | [-0.1786, -0.0030] | 0.2500 | 1.0000 | 0/3 |
| R2_static | R0_static | -0.0473 | [-0.1113, 0.0133] | 0.2500 | 1.0000 | 0/3 |
| R3_static | R0_static | -0.0601 | [-0.1675, 0.0336] | 0.5000 | 1.0000 | 1/2 |
| R2_static | R1_static | 0.0426 | [-0.0329, 0.1147] | 0.5000 | 1.0000 | 2/1 |
| R3_static | R1_static | 0.0298 | [-0.1235, 0.1425] | 1.0000 | 1.0000 | 2/1 |
| R3_static | R2_static | -0.0128 | [-0.1151, 0.0828] | 0.7500 | 1.0000 | 1/2 |
| R1_threshold | R0_threshold | 0.0738 | [0.0241, 0.1212] | 0.2500 | 1.0000 | 3/0 |
| R2_threshold | R0_threshold | 0.0457 | [0.0241, 0.0681] | 0.2500 | 1.0000 | 3/0 |
| R3_threshold | R0_threshold | -0.0257 | [-0.0360, -0.0158] | 0.2500 | 1.0000 | 0/3 |
| R2_threshold | R1_threshold | -0.0281 | [-0.0732, 0.0162] | 0.5000 | 1.0000 | 1/2 |
| R3_threshold | R1_threshold | -0.0995 | [-0.1429, -0.0546] | 0.2500 | 1.0000 | 0/3 |
| R3_threshold | R2_threshold | -0.0713 | [-0.0929, -0.0509] | 0.2500 | 1.0000 | 0/3 |
| R1_replay | R0_threshold | 0.0732 | [0.0233, 0.1206] | 0.2500 | 1.0000 | 3/0 |
| R2_replay | R0_threshold | 0.0450 | [0.0235, 0.0676] | 0.2500 | 1.0000 | 3/0 |
| R3_replay | R0_threshold | -0.0254 | [-0.0359, -0.0153] | 0.2500 | 1.0000 | 0/3 |

### latency_p50_s

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | 0.0054 | [0.0044, 0.0064] | 0.2500 | 1.0000 | 3/0 |
| R2_static | R0_static | 0.0012 | [-4.164e-05, 0.0025] | 0.5000 | 1.0000 | 2/1 |
| R3_static | R0_static | 0.0060 | [0.0029, 0.0096] | 0.2500 | 1.0000 | 3/0 |
| R2_static | R1_static | -0.0042 | [-0.0059, -0.0023] | 0.2500 | 1.0000 | 0/3 |
| R3_static | R1_static | 0.0005273 | [-0.0028, 0.0041] | 0.7500 | 1.0000 | 2/1 |
| R3_static | R2_static | 0.0047 | [0.0011, 0.0097] | 0.2500 | 1.0000 | 3/0 |
| R1_threshold | R0_threshold | 0.0013 | [0.0011, 0.0015] | 0.2500 | 1.0000 | 3/0 |
| R2_threshold | R0_threshold | 0.0008598 | [0.000654, 0.0011] | 0.2500 | 1.0000 | 3/0 |
| R3_threshold | R0_threshold | -0.0004583 | [-0.0005987, -0.0003208] | 0.2500 | 1.0000 | 0/3 |
| R2_threshold | R1_threshold | -0.0004151 | [-0.0006356, -0.0001971] | 0.2500 | 1.0000 | 0/3 |
| R3_threshold | R1_threshold | -0.0017 | [-0.0019, -0.0016] | 0.2500 | 1.0000 | 0/3 |
| R3_threshold | R2_threshold | -0.0013 | [-0.0016, -0.0011] | 0.2500 | 1.0000 | 0/3 |
| R1_replay | R0_threshold | 0.0013 | [0.0011, 0.0014] | 0.2500 | 1.0000 | 3/0 |
| R2_replay | R0_threshold | 0.0008119 | [0.0006122, 0.000975] | 0.2500 | 1.0000 | 3/0 |
| R3_replay | R0_threshold | -0.000406 | [-0.0005194, -0.0002864] | 0.2500 | 1.0000 | 0/3 |

### timeout_rate

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | -0.0338 | [-0.0387, -0.0288] | 0.2500 | 1.0000 | 0/3 |
| R2_static | R0_static | -0.0238 | [-0.0265, -0.0208] | 0.2500 | 1.0000 | 0/3 |
| R3_static | R0_static | 0.0155 | [0.0122, 0.0186] | 0.2500 | 1.0000 | 3/0 |
| R2_static | R1_static | 0.0100 | [0.0048, 0.0151] | 0.2500 | 1.0000 | 3/0 |
| R3_static | R1_static | 0.0493 | [0.0456, 0.0530] | 0.2500 | 1.0000 | 3/0 |
| R3_static | R2_static | 0.0393 | [0.0355, 0.0432] | 0.2500 | 1.0000 | 3/0 |
| R1_threshold | R0_threshold | -0.0270 | [-0.0312, -0.0230] | 0.2500 | 1.0000 | 0/3 |
| R2_threshold | R0_threshold | -0.0183 | [-0.0220, -0.0140] | 0.2500 | 1.0000 | 0/3 |
| R3_threshold | R0_threshold | 0.0105 | [0.0079, 0.0129] | 0.2500 | 1.0000 | 3/0 |
| R2_threshold | R1_threshold | 0.0087 | [0.0042, 0.0131] | 0.2500 | 1.0000 | 3/0 |
| R3_threshold | R1_threshold | 0.0376 | [0.0348, 0.0401] | 0.2500 | 1.0000 | 3/0 |
| R3_threshold | R2_threshold | 0.0289 | [0.0243, 0.0332] | 0.2500 | 1.0000 | 3/0 |
| R1_replay | R0_threshold | -0.0272 | [-0.0314, -0.0233] | 0.2500 | 1.0000 | 0/3 |
| R2_replay | R0_threshold | -0.0183 | [-0.0219, -0.0140] | 0.2500 | 1.0000 | 0/3 |
| R3_replay | R0_threshold | 0.0099 | [0.0078, 0.0121] | 0.2500 | 1.0000 | 3/0 |

### queue_backlog_mean

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | -7.2831 | [-8.4674, -6.3133] | 0.2500 | 1.0000 | 0/3 |
| R2_static | R0_static | -5.0131 | [-5.7492, -4.2841] | 0.2500 | 1.0000 | 0/3 |
| R3_static | R0_static | 1.9345 | [1.3204, 2.6984] | 0.2500 | 1.0000 | 3/0 |
| R2_static | R1_static | 2.2700 | [0.9733, 3.7988] | 0.2500 | 1.0000 | 3/0 |
| R3_static | R1_static | 9.2175 | [8.2120, 10.1977] | 0.2500 | 1.0000 | 3/0 |
| R3_static | R2_static | 6.9476 | [5.8193, 8.2093] | 0.2500 | 1.0000 | 3/0 |
| R1_threshold | R0_threshold | -5.5002 | [-6.2988, -4.6702] | 0.2500 | 1.0000 | 0/3 |
| R2_threshold | R0_threshold | -3.6163 | [-4.3864, -2.7534] | 0.2500 | 1.0000 | 0/3 |
| R3_threshold | R0_threshold | 0.8713 | [0.4445, 1.3024] | 0.2500 | 1.0000 | 3/0 |
| R2_threshold | R1_threshold | 1.8840 | [1.0651, 2.6796] | 0.2500 | 1.0000 | 3/0 |
| R3_threshold | R1_threshold | 6.3716 | [5.7059, 6.9235] | 0.2500 | 1.0000 | 3/0 |
| R3_threshold | R2_threshold | 4.4876 | [3.5481, 5.4318] | 0.2500 | 1.0000 | 3/0 |
| R1_replay | R0_threshold | -5.5343 | [-6.3373, -4.7190] | 0.2500 | 1.0000 | 0/3 |
| R2_replay | R0_threshold | -3.6141 | [-4.3734, -2.7550] | 0.2500 | 1.0000 | 0/3 |
| R3_replay | R0_threshold | 0.7697 | [0.4343, 1.1831] | 0.2500 | 1.0000 | 3/0 |

### cost_total

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R2_static | R0_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R3_static | R0_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R2_static | R1_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R3_static | R1_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R3_static | R2_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R1_threshold | R0_threshold | -2.7577 | [-6.6479, 0.4937] | 0.5000 | 1.0000 | 1/2 |
| R2_threshold | R0_threshold | -2.5365 | [-5.8697, -0.5683] | 0.2500 | 1.0000 | 0/3 |
| R3_threshold | R0_threshold | -0.9003 | [-4.1442, 2.4685] | 0.5000 | 1.0000 | 1/2 |
| R2_threshold | R1_threshold | 0.2212 | [-4.1762, 4.3151] | 0.7500 | 1.0000 | 2/1 |
| R3_threshold | R1_threshold | 1.8573 | [-2.6479, 6.9924] | 0.5000 | 1.0000 | 2/1 |
| R3_threshold | R2_threshold | 1.6362 | [-1.0463, 6.0947] | 0.5000 | 1.0000 | 2/1 |
| R1_replay | R0_threshold | -4.737e-16 | [-1.895e-15, 0.0000] | 1.0000 | 1.0000 | 0/1 |
| R2_replay | R0_threshold | -4.737e-16 | [-1.895e-15, 0.0000] | 1.0000 | 1.0000 | 0/1 |
| R3_replay | R0_threshold | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |

### cost_per_successful_request

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | -0.0001373 | [-0.0001574, -0.0001158] | 0.2500 | 1.0000 | 0/3 |
| R2_static | R0_static | -9.741e-05 | [-0.0001082, -8.585e-05] | 0.2500 | 1.0000 | 0/3 |
| R3_static | R0_static | 6.578e-05 | [5.137e-05, 7.958e-05] | 0.2500 | 1.0000 | 3/0 |
| R2_static | R1_static | 3.989e-05 | [1.852e-05, 6.036e-05] | 0.2500 | 1.0000 | 3/0 |
| R3_static | R1_static | 0.0002031 | [0.0001847, 0.0002222] | 0.2500 | 1.0000 | 3/0 |
| R3_static | R2_static | 0.0001632 | [0.0001462, 0.0001807] | 0.2500 | 1.0000 | 3/0 |
| R1_threshold | R0_threshold | -0.0003863 | [-0.0006111, -0.0001833] | 0.2500 | 1.0000 | 0/3 |
| R2_threshold | R0_threshold | -0.0003022 | [-0.0004818, -0.0001851] | 0.2500 | 1.0000 | 0/3 |
| R3_threshold | R0_threshold | 4.031e-05 | [-0.0001501, 0.0002379] | 1.0000 | 1.0000 | 1/2 |
| R2_threshold | R1_threshold | 8.417e-05 | [-0.0001559, 0.0003161] | 0.7500 | 1.0000 | 2/1 |
| R3_threshold | R1_threshold | 0.0004266 | [0.000153, 0.0007164] | 0.2500 | 1.0000 | 3/0 |
| R3_threshold | R2_threshold | 0.0003425 | [0.0001821, 0.0006051] | 0.2500 | 1.0000 | 3/0 |
| R1_replay | R0_threshold | -0.0002392 | [-0.0002898, -0.0001961] | 0.2500 | 1.0000 | 0/3 |
| R2_replay | R0_threshold | -0.000165 | [-0.0002029, -0.0001223] | 0.2500 | 1.0000 | 0/3 |
| R3_replay | R0_threshold | 8.912e-05 | [7.148e-05, 0.0001072] | 0.2500 | 1.0000 | 3/0 |

### quality_degradation_mean

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | 0.0017 | [0.0015, 0.0020] | 0.2500 | 1.0000 | 3/0 |
| R2_static | R0_static | 0.0012 | [0.0011, 0.0013] | 0.2500 | 1.0000 | 3/0 |
| R3_static | R0_static | -0.0005842 | [-0.0007995, -0.0004228] | 0.2500 | 1.0000 | 0/3 |
| R2_static | R1_static | -0.0005217 | [-0.0008081, -0.000245] | 0.2500 | 1.0000 | 0/3 |
| R3_static | R1_static | -0.0023 | [-0.0026, -0.0020] | 0.2500 | 1.0000 | 0/3 |
| R3_static | R2_static | -0.0018 | [-0.0021, -0.0016] | 0.2500 | 1.0000 | 0/3 |
| R1_threshold | R0_threshold | 0.0014 | [0.0012, 0.0016] | 0.2500 | 1.0000 | 3/0 |
| R2_threshold | R0_threshold | 0.0009269 | [0.0007438, 0.0011] | 0.2500 | 1.0000 | 3/0 |
| R3_threshold | R0_threshold | -0.0003505 | [-0.0004184, -0.0002941] | 0.2500 | 1.0000 | 0/3 |
| R2_threshold | R1_threshold | -0.0005055 | [-0.000721, -0.000281] | 0.2500 | 1.0000 | 0/3 |
| R3_threshold | R1_threshold | -0.0018 | [-0.0020, -0.0016] | 0.2500 | 1.0000 | 0/3 |
| R3_threshold | R2_threshold | -0.0013 | [-0.0014, -0.0011] | 0.2500 | 1.0000 | 0/3 |
| R1_replay | R0_threshold | 0.0014 | [0.0012, 0.0016] | 0.2500 | 1.0000 | 3/0 |
| R2_replay | R0_threshold | 0.0009229 | [0.000741, 0.0011] | 0.2500 | 1.0000 | 3/0 |
| R3_replay | R0_threshold | -0.0003439 | [-0.0004166, -0.0002851] | 0.2500 | 1.0000 | 0/3 |

### scaling_oscillations

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R2_static | R0_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R3_static | R0_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R2_static | R1_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R3_static | R1_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R3_static | R2_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R1_threshold | R0_threshold | -0.8833 | [-1.0333, -0.7167] | 0.2500 | 1.0000 | 0/3 |
| R2_threshold | R0_threshold | -0.4500 | [-0.6500, -0.2667] | 0.2500 | 1.0000 | 0/3 |
| R3_threshold | R0_threshold | -0.8833 | [-1.0167, -0.7500] | 0.2500 | 1.0000 | 0/3 |
| R2_threshold | R1_threshold | 0.4333 | [0.2333, 0.6333] | 0.2500 | 1.0000 | 3/0 |
| R3_threshold | R1_threshold | 0.0000 | [-0.1000, 0.1167] | 1.0000 | 1.0000 | 0/0 |
| R3_threshold | R2_threshold | -0.4333 | [-0.6333, -0.2333] | 0.2500 | 1.0000 | 0/3 |
| R1_replay | R0_threshold | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R2_replay | R0_threshold | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R3_replay | R0_threshold | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |

## Exploratory analyses

p99 log-ratio sensitivity (log(1.10) = 0.0953 is the descriptive counterpart of the +10 % margin):

* H1s: mean log ratio -1.0806, 95 % CI [-1.3582, -0.7805], p 0.2500
* H1t: mean log ratio -0.9402, 95 % CI [-1.2110, -0.6960], p 0.2500
* H2: mean log ratio -0.3253, 95 % CI [-0.7307, 0.2405], p 0.5000
* H3: mean log ratio -0.5307, 95 % CI [-0.8700, -0.1825], p 0.2500
* H4: mean log ratio -0.9514, 95 % CI [-1.2190, -0.7105], p 0.2500

Conditional fallback analysis (checkpoints with at least one ineligible original pick):

* H1s: 3 of 3 checkpoints, success-rate Delta 0.0337, one-sided p 0.1250
* H1t: 3 of 3 checkpoints, success-rate Delta 0.0269, one-sided p 0.1250
* H2: 3 of 3 checkpoints, success-rate Delta 0.0489, one-sided p 0.1250
* H3: 3 of 3 checkpoints, success-rate Delta 0.0100, one-sided p 0.1250
* H4: 3 of 3 checkpoints, success-rate Delta 0.0271, one-sided p 0.1250

## Per-checkpoint diagnostics (worker_failures)

| checkpoint | cell | ineligible-pick rate | fallback rate |
|---|---|---|---|
| routing_s11 | R0_static | 0.0638 | 0.0638 |
| routing_s11 | R0_threshold | 0.0359 | 0.0359 |
| routing_s11 | R1_static | 0.0478 | 0.0000 |
| routing_s11 | R1_threshold | 0.0263 | 0.0000 |
| routing_s11 | R1_replay | 0.0257 | 0.0000 |
| routing_s11 | R2_static | 0.0426 | 0.0000 |
| routing_s11 | R2_threshold | 0.0232 | 0.0000 |
| routing_s11 | R2_replay | 0.0232 | 0.0000 |
| routing_s11 | R3_static | 0.0609 | 0.0000 |
| routing_s11 | R3_threshold | 0.0368 | 0.0000 |
| routing_s11 | R3_replay | 0.0358 | 0.0000 |
| routing_s12 | R0_static | 0.0579 | 0.0579 |
| routing_s12 | R0_threshold | 0.0375 | 0.0375 |
| routing_s12 | R1_static | 0.0419 | 0.0000 |
| routing_s12 | R1_threshold | 0.0252 | 0.0000 |
| routing_s12 | R1_replay | 0.0252 | 0.0000 |
| routing_s12 | R2_static | 0.0394 | 0.0000 |
| routing_s12 | R2_threshold | 0.0225 | 0.0000 |
| routing_s12 | R2_replay | 0.0225 | 0.0000 |
| routing_s12 | R3_static | 0.0644 | 0.0000 |
| routing_s12 | R3_threshold | 0.0380 | 0.0000 |
| routing_s12 | R3_replay | 0.0380 | 0.0000 |
| routing_s13 | R0_static | 0.0608 | 0.0608 |
| routing_s13 | R0_threshold | 0.0366 | 0.0366 |
| routing_s13 | R1_static | 0.0348 | 0.0000 |
| routing_s13 | R1_threshold | 0.0150 | 0.0000 |
| routing_s13 | R1_replay | 0.0150 | 0.0000 |
| routing_s13 | R2_static | 0.0328 | 0.0000 |
| routing_s13 | R2_threshold | 0.0158 | 0.0000 |
| routing_s13 | R2_replay | 0.0159 | 0.0000 |
| routing_s13 | R3_static | 0.0754 | 0.0000 |
| routing_s13 | R3_threshold | 0.0396 | 0.0000 |
| routing_s13 | R3_replay | 0.0395 | 0.0000 |
