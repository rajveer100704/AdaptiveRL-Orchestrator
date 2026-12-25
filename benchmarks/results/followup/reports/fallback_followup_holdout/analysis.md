# Fallback-ranking follow-up: confirmatory analysis

Registration version 1.0. Records: `benchmarks\results\followup\raw\fallback_followup_holdout\episodes.jsonl`. Checkpoints (K = 16): routing_s40, routing_s48, routing_s56, routing_s64, routing_s72, routing_s80, routing_s88, routing_s96, routing_s104, routing_s112, routing_s120, routing_s128, routing_s136, routing_s144, routing_s152, routing_s160. Seeds per checkpoint: 20. Bootstrap resamples: 10000.

## Confirmatory tests (one-sided, Holm over 10, alpha 0.025)

| test | statistic | boundary | estimate | one-sided 97.5 % bound | p (exact) | p (Holm) | favourable | unfavourable | passed |
|---|---|---|---|---|---|---|---|---|---|
| H1s.success_sup | delta (>) | +0 | 0.0078 | 0.0005622 | 0.0306 | 0.1174 | 10 | 6 | no |
| H1s.p99_ni | rho (<) | +0.1 | -0.2104 | -0.0958 | 6.104e-05 | 0.0005493 | 13 | 3 | yes |
| H1t.success_sup | delta (>) | +0 | 0.0069 | 0.0015 | 0.0147 | 0.0880 | 11 | 5 | no |
| H1t.p99_ni | rho (<) | +0.1 | -0.2144 | -0.0035 | 0.0045 | 0.0318 | 11 | 5 | no |
| H2.success_sup | delta (>) | +0 | 0.0165 | 0.0097 | 1.526e-05 | 0.0001526 | 16 | 0 | yes |
| H2.p99_sup | delta (<) | +0 | 0.4969 | 0.8988 | 0.9861 | 0.9861 | 2 | 14 | no |
| H3.success_ni | delta (>) | -0.005 | -0.0014 | -0.0085 | 0.1788 | 0.3577 | 8 | 8 | no |
| H3.p99_ni | rho (<) | +0.1 | -0.1599 | -0.0191 | 0.0010 | 0.0082 | 12 | 4 | yes |
| H4.success_sup | delta (>) | +0 | 0.0069 | 0.0015 | 0.0147 | 0.0880 | 11 | 5 | no |
| H4.p99_sup | delta (<) | +0 | -0.5391 | -0.0091 | 0.0294 | 0.1174 | 11 | 5 | no |

Delta is A - B in absolute units; rho is Delta divided by the comparator mean; favourable means in the direction of H1 relative to 0.

## Acceptance

| hypothesis | verdict | unmet conditions |
|---|---|---|
| H1s | **not accepted** | test H1s.success_sup passed; >= 13 of 16 checkpoints favourable |
| H1t | **not accepted** | test H1t.success_sup passed; test H1t.p99_ni passed; >= 13 of 16 checkpoints favourable |
| H2 | **accepted** | none |
| H3 | **not accepted** | test H3.success_ni passed |
| H4 | **not accepted** | test H4.success_sup passed |

Separate confirmatory claim H2.p99_sup: not passed.

Separate confirmatory claim H4.p99_sup: not passed.

H4 interpretation: action-controlled sensitivity comparison (D2 topology check passed).

Registered interpretation flags:

* evidence_vs_uniform_random_fallback: no
* evidence_vs_configuration_informed_priority: yes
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
| H1s | latency_p50_s | rho | 0.0162 | [0.0084, 0.0232] | +0.05 | no |
| H1s | latency_p95_s | rho | 0.0318 | [-0.0721, 0.1604] | +0.1 | no |
| H1s | quality_degradation_mean | delta | 0.000215 | [-0.0001292, 0.0005919] | +0.005 | no |
| H1t | cost_total | rho | -0.0056 | [-0.0098, -0.0013] | +0.02 | no |
| H1t | latency_p50_s | rho | 0.0028 | [0.0004581, 0.0052] | +0.05 | no |
| H1t | latency_p95_s | rho | 0.0726 | [0.0037, 0.1600] | +0.1 | no |
| H1t | quality_degradation_mean | delta | 0.0002018 | [-4.392e-05, 0.0004756] | +0.005 | no |
| H2 | quality_degradation_mean | delta | 0.0006588 | [0.0003097, 0.0010] | +0.005 | no |
| H3 | quality_degradation_mean | delta | -0.0002048 | [-0.0004917, 0.0001093] | +0.005 | no |
| H4 | quality_degradation_mean | delta | 0.0002028 | [-4.158e-05, 0.0004753] | +0.005 | no |

## D2 topology manipulation check

* R1 replay (320 episodes): median post-divergence agreement 100.0000 %, median whole-episode 100.0000 %, below 90 % post-divergence 0.0000 %, no-divergence pairs 0, episodes with missing snapshots 0, replay-created empty-pool ticks 0; **check passed** (threshold 90 %)
* R2 replay (320 episodes): median post-divergence agreement 100.0000 %, median whole-episode 100.0000 %, below 90 % post-divergence 0.0000 %, no-divergence pairs 0, episodes with missing snapshots 0, replay-created empty-pool ticks 0
* R3 replay (320 episodes): median post-divergence agreement 100.0000 %, median whole-episode 100.0000 %, below 90 % post-divergence 0.0000 %, no-divergence pairs 0, episodes with missing snapshots 0, replay-created empty-pool ticks 0

## Secondary contrasts (worker_failures; Holm within each metric; two-sided)

### success_rate

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | 0.0078 | [0.0005622, 0.0152] | 0.0611 | 0.1834 | 10/6 |
| R2_static | R0_static | 0.0092 | [0.0051, 0.0138] | 3.052e-05 | 0.0004578 | 16/0 |
| R3_static | R0_static | -0.0087 | [-0.0126, -0.0042] | 0.0026 | 0.0208 | 2/14 |
| R2_static | R1_static | 0.0014 | [-0.0058, 0.0085] | 0.7163 | 1.0000 | 8/8 |
| R3_static | R1_static | -0.0165 | [-0.0235, -0.0097] | 3.052e-05 | 0.0004578 | 0/16 |
| R3_static | R2_static | -0.0179 | [-0.0234, -0.0122] | 0.0001221 | 0.0012 | 1/15 |
| R1_threshold | R0_threshold | 0.0069 | [0.0015, 0.0124] | 0.0294 | 0.1510 | 11/5 |
| R2_threshold | R0_threshold | 0.0076 | [0.0043, 0.0112] | 6.104e-05 | 0.0007324 | 15/1 |
| R3_threshold | R0_threshold | -0.0047 | [-0.0078, -0.0011] | 0.0216 | 0.1510 | 3/13 |
| R2_threshold | R1_threshold | 0.0006632 | [-0.0049, 0.0062] | 0.8248 | 1.0000 | 8/8 |
| R3_threshold | R1_threshold | -0.0116 | [-0.0170, -0.0065] | 3.052e-05 | 0.0004578 | 0/16 |
| R3_threshold | R2_threshold | -0.0123 | [-0.0167, -0.0078] | 0.0002747 | 0.0025 | 1/15 |
| R1_replay | R0_threshold | 0.0069 | [0.0015, 0.0124] | 0.0293 | 0.1510 | 11/5 |
| R2_replay | R0_threshold | 0.0076 | [0.0043, 0.0112] | 6.104e-05 | 0.0007324 | 15/1 |
| R3_replay | R0_threshold | -0.0047 | [-0.0078, -0.0011] | 0.0216 | 0.1510 | 3/13 |

### latency_p99_s

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | -0.7656 | [-1.2027, -0.3413] | 0.0033 | 0.0294 | 3/13 |
| R2_static | R0_static | -0.1793 | [-0.5082, 0.0849] | 0.2873 | 0.5030 | 9/7 |
| R3_static | R0_static | -1.2625 | [-1.4830, -1.0239] | 3.052e-05 | 0.0004578 | 0/16 |
| R2_static | R1_static | 0.5863 | [0.1384, 1.0003] | 0.0201 | 0.1606 | 12/4 |
| R3_static | R1_static | -0.4969 | [-0.8988, -0.1025] | 0.0278 | 0.1668 | 2/14 |
| R3_static | R2_static | -1.0832 | [-1.3649, -0.7718] | 0.0001221 | 0.0013 | 2/14 |
| R1_threshold | R0_threshold | -0.5444 | [-1.0527, -0.0136] | 0.0562 | 0.2811 | 5/11 |
| R2_threshold | R0_threshold | 0.2580 | [-0.0993, 0.6216] | 0.1677 | 0.5030 | 10/6 |
| R3_threshold | R0_threshold | -1.4340 | [-1.6829, -1.1880] | 3.052e-05 | 0.0004578 | 0/16 |
| R2_threshold | R1_threshold | 0.8025 | [0.1935, 1.3867] | 0.0213 | 0.1606 | 11/5 |
| R3_threshold | R1_threshold | -0.8896 | [-1.4371, -0.3992] | 0.0014 | 0.0137 | 2/14 |
| R3_threshold | R2_threshold | -1.6921 | [-2.0337, -1.3135] | 6.104e-05 | 0.0007324 | 1/15 |
| R1_replay | R0_threshold | -0.5391 | [-1.0479, -0.0091] | 0.0587 | 0.2811 | 5/11 |
| R2_replay | R0_threshold | 0.2579 | [-0.0994, 0.6216] | 0.1679 | 0.5030 | 10/6 |
| R3_replay | R0_threshold | -1.4173 | [-1.6627, -1.1735] | 3.052e-05 | 0.0004578 | 0/16 |

### latency_p95_s

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | 0.0170 | [-0.0582, 0.1048] | 0.6751 | 0.9604 | 7/9 |
| R2_static | R0_static | 0.0782 | [0.0349, 0.1246] | 0.000824 | 0.0091 | 15/1 |
| R3_static | R0_static | -0.0233 | [-0.0582, 0.0119] | 0.0626 | 0.5630 | 5/11 |
| R2_static | R1_static | 0.0612 | [-0.0331, 0.1445] | 0.1567 | 0.6267 | 12/4 |
| R3_static | R1_static | -0.0403 | [-0.1290, 0.0337] | 0.3201 | 0.9604 | 8/8 |
| R3_static | R2_static | -0.1016 | [-0.1572, -0.0483] | 0.0002747 | 0.0036 | 2/14 |
| R1_threshold | R0_threshold | 0.0164 | [-0.0007495, 0.0365] | 0.0864 | 0.6047 | 9/7 |
| R2_threshold | R0_threshold | 0.0270 | [0.0104, 0.0545] | 3.052e-05 | 0.0004578 | 16/0 |
| R3_threshold | R0_threshold | -0.0091 | [-0.0182, 0.0018] | 0.0756 | 0.6047 | 4/12 |
| R2_threshold | R1_threshold | 0.0106 | [-0.0152, 0.0429] | 0.4739 | 0.9604 | 11/5 |
| R3_threshold | R1_threshold | -0.0255 | [-0.0469, -0.0090] | 0.000885 | 0.0091 | 2/14 |
| R3_threshold | R2_threshold | -0.0361 | [-0.0651, -0.0163] | 0.0006104 | 0.0073 | 1/15 |
| R1_replay | R0_threshold | 0.0166 | [-0.0006158, 0.0367] | 0.0826 | 0.6047 | 9/7 |
| R2_replay | R0_threshold | 0.0272 | [0.0105, 0.0545] | 3.052e-05 | 0.0004578 | 16/0 |
| R3_replay | R0_threshold | -0.0088 | [-0.0178, 0.0020] | 0.0812 | 0.6047 | 4/12 |

### latency_p50_s

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | 0.0026 | [0.0011, 0.0038] | 0.0030 | 0.0326 | 13/3 |
| R2_static | R0_static | 0.0013 | [-0.000124, 0.0036] | 0.1296 | 0.5184 | 10/6 |
| R3_static | R0_static | 0.0048 | [0.0021, 0.0074] | 0.0042 | 0.0415 | 13/3 |
| R2_static | R1_static | -0.0013 | [-0.0036, 0.0020] | 0.4460 | 0.8919 | 4/12 |
| R3_static | R1_static | 0.0022 | [0.0003775, 0.0042] | 0.0299 | 0.2041 | 12/4 |
| R3_static | R2_static | 0.0035 | [-0.0011, 0.0073] | 0.1317 | 0.5184 | 13/3 |
| R1_threshold | R0_threshold | 0.0002966 | [4.895e-05, 0.0005483] | 0.0383 | 0.2041 | 11/5 |
| R2_threshold | R0_threshold | 0.0003255 | [0.0001674, 0.0004983] | 0.0002747 | 0.0033 | 15/1 |
| R3_threshold | R0_threshold | -0.0002402 | [-0.0003993, -6.837e-05] | 0.0158 | 0.1423 | 3/13 |
| R2_threshold | R1_threshold | 2.887e-05 | [-0.0002235, 0.0002791] | 0.8295 | 0.8919 | 8/8 |
| R3_threshold | R1_threshold | -0.0005368 | [-0.0007883, -0.0003074] | 3.052e-05 | 0.0004578 | 0/16 |
| R3_threshold | R2_threshold | -0.0005657 | [-0.0007707, -0.0003602] | 0.0002136 | 0.0028 | 1/15 |
| R1_replay | R0_threshold | 0.0003172 | [7.429e-05, 0.0005613] | 0.0261 | 0.2041 | 11/5 |
| R2_replay | R0_threshold | 0.0003445 | [0.0001965, 0.0005109] | 3.052e-05 | 0.0004578 | 16/0 |
| R3_replay | R0_threshold | -0.0001951 | [-0.0003324, -4.134e-05] | 0.0255 | 0.2041 | 3/13 |

### timeout_rate

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | -0.0078 | [-0.0152, -0.0004616] | 0.0646 | 0.1938 | 6/10 |
| R2_static | R0_static | -0.0092 | [-0.0138, -0.0051] | 3.052e-05 | 0.0004578 | 0/16 |
| R3_static | R0_static | 0.0089 | [0.0044, 0.0128] | 0.0024 | 0.0193 | 14/2 |
| R2_static | R1_static | -0.0015 | [-0.0086, 0.0058] | 0.7068 | 1.0000 | 8/8 |
| R3_static | R1_static | 0.0166 | [0.0098, 0.0238] | 3.052e-05 | 0.0004578 | 16/0 |
| R3_static | R2_static | 0.0181 | [0.0124, 0.0237] | 0.0001221 | 0.0012 | 15/1 |
| R1_threshold | R0_threshold | -0.0069 | [-0.0124, -0.0015] | 0.0309 | 0.1546 | 5/11 |
| R2_threshold | R0_threshold | -0.0076 | [-0.0113, -0.0043] | 6.104e-05 | 0.0007324 | 1/15 |
| R3_threshold | R0_threshold | 0.0048 | [0.0012, 0.0080] | 0.0196 | 0.1367 | 13/3 |
| R2_threshold | R1_threshold | -0.00071 | [-0.0063, 0.0049] | 0.8145 | 1.0000 | 8/8 |
| R3_threshold | R1_threshold | 0.0117 | [0.0066, 0.0172] | 3.052e-05 | 0.0004578 | 16/0 |
| R3_threshold | R2_threshold | 0.0124 | [0.0079, 0.0169] | 0.0002747 | 0.0025 | 15/1 |
| R1_replay | R0_threshold | -0.0069 | [-0.0124, -0.0015] | 0.0309 | 0.1546 | 5/11 |
| R2_replay | R0_threshold | -0.0076 | [-0.0113, -0.0043] | 6.104e-05 | 0.0007324 | 1/15 |
| R3_replay | R0_threshold | 0.0048 | [0.0012, 0.0080] | 0.0195 | 0.1367 | 13/3 |

### queue_backlog_mean

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | -1.7436 | [-3.1762, -0.4135] | 0.0301 | 0.1805 | 8/8 |
| R2_static | R0_static | -1.4625 | [-2.4227, -0.6331] | 0.0008545 | 0.0111 | 3/13 |
| R3_static | R0_static | 0.9583 | [0.1672, 1.6588] | 0.0304 | 0.1805 | 12/4 |
| R2_static | R1_static | 0.2811 | [-0.9046, 1.6214] | 0.6831 | 1.0000 | 7/9 |
| R3_static | R1_static | 2.7019 | [1.5447, 4.0006] | 0.0001526 | 0.0023 | 15/1 |
| R3_static | R2_static | 2.4208 | [1.4292, 3.3823] | 0.0005188 | 0.0073 | 15/1 |
| R1_threshold | R0_threshold | -1.3310 | [-2.3063, -0.4386] | 0.0113 | 0.0901 | 5/11 |
| R2_threshold | R0_threshold | -1.0363 | [-1.7138, -0.4506] | 0.000946 | 0.0114 | 4/12 |
| R3_threshold | R0_threshold | 0.1465 | [-0.3526, 0.5922] | 0.5692 | 1.0000 | 10/6 |
| R2_threshold | R1_threshold | 0.2947 | [-0.5694, 1.2462] | 0.5510 | 1.0000 | 8/8 |
| R3_threshold | R1_threshold | 1.4775 | [0.6691, 2.3964] | 0.0016 | 0.0165 | 13/3 |
| R3_threshold | R2_threshold | 1.1828 | [0.4918, 1.8824] | 0.0049 | 0.0439 | 13/3 |
| R1_replay | R0_threshold | -1.3245 | [-2.3012, -0.4357] | 0.0116 | 0.0901 | 5/11 |
| R2_replay | R0_threshold | -1.0340 | [-1.7113, -0.4460] | 0.0009766 | 0.0114 | 4/12 |
| R3_replay | R0_threshold | 0.1581 | [-0.3450, 0.6102] | 0.5415 | 1.0000 | 10/6 |

### cost_total

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R2_static | R0_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R3_static | R0_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R2_static | R1_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R3_static | R1_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R3_static | R2_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R1_threshold | R0_threshold | -0.8895 | [-1.5416, -0.2274] | 0.0021 | 0.0311 | 1/15 |
| R2_threshold | R0_threshold | -0.2049 | [-1.0465, 0.5409] | 0.4442 | 1.0000 | 8/8 |
| R3_threshold | R0_threshold | 0.0562 | [-0.9344, 1.3062] | 0.8844 | 1.0000 | 7/9 |
| R2_threshold | R1_threshold | 0.6847 | [-0.2601, 1.5083] | 0.0710 | 0.9232 | 14/2 |
| R3_threshold | R1_threshold | 0.9457 | [-0.0469, 2.2205] | 0.0308 | 0.4307 | 8/8 |
| R3_threshold | R2_threshold | 0.2610 | [-0.8001, 1.5897] | 0.5123 | 1.0000 | 8/8 |
| R1_replay | R0_threshold | -1.776e-16 | [-8.882e-16, 4.441e-16] | 1.0000 | 1.0000 | 3/5 |
| R2_replay | R0_threshold | -8.882e-17 | [-6.217e-16, 4.441e-16] | 1.0000 | 1.0000 | 2/3 |
| R3_replay | R0_threshold | -1.776e-16 | [-8.882e-16, 5.329e-16] | 1.0000 | 1.0000 | 2/5 |

### cost_per_successful_request

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | -3.096e-05 | [-6.127e-05, -1.087e-06] | 0.0705 | 0.2821 | 6/10 |
| R2_static | R0_static | -3.819e-05 | [-5.698e-05, -2.131e-05] | 3.052e-05 | 0.0004578 | 0/16 |
| R3_static | R0_static | 3.782e-05 | [1.868e-05, 5.507e-05] | 0.0024 | 0.0217 | 14/2 |
| R2_static | R1_static | -7.231e-06 | [-3.685e-05, 2.253e-05] | 0.6530 | 0.8133 | 8/8 |
| R3_static | R1_static | 6.877e-05 | [4.097e-05, 9.796e-05] | 3.052e-05 | 0.0004578 | 16/0 |
| R3_static | R2_static | 7.601e-05 | [5.149e-05, 9.997e-05] | 0.0001221 | 0.0013 | 15/1 |
| R1_threshold | R0_threshold | -0.0001061 | [-0.0001665, -4.955e-05] | 0.0004272 | 0.0043 | 3/13 |
| R2_threshold | R0_threshold | -8.051e-05 | [-0.0001401, -2.519e-05] | 0.0043 | 0.0301 | 2/14 |
| R3_threshold | R0_threshold | 4.718e-05 | [-2.075e-05, 0.0001287] | 0.1407 | 0.4221 | 10/6 |
| R2_threshold | R1_threshold | 2.561e-05 | [-4.175e-05, 9.18e-05] | 0.4066 | 0.8133 | 9/7 |
| R3_threshold | R1_threshold | 0.0001533 | [8.356e-05, 0.0002412] | 3.052e-05 | 0.0004578 | 16/0 |
| R3_threshold | R2_threshold | 0.0001277 | [5.163e-05, 0.0002143] | 0.0025 | 0.0217 | 12/4 |
| R1_replay | R0_threshold | -5.747e-05 | [-0.0001053, -9.493e-06] | 0.0388 | 0.1938 | 5/11 |
| R2_replay | R0_threshold | -6.96e-05 | [-0.0001043, -3.914e-05] | 3.052e-05 | 0.0004578 | 0/16 |
| R3_replay | R0_threshold | 4.395e-05 | [9.561e-06, 7.406e-05] | 0.0242 | 0.1450 | 13/3 |

### quality_degradation_mean

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | 0.000215 | [-0.0001292, 0.0005919] | 0.2769 | 0.7970 | 6/10 |
| R2_static | R0_static | 0.0004197 | [0.0001769, 0.0006915] | 0.0031 | 0.0189 | 12/4 |
| R3_static | R0_static | -0.0004439 | [-0.0005197, -0.0003711] | 3.052e-05 | 0.0004578 | 0/16 |
| R2_static | R1_static | 0.0002048 | [-0.0001093, 0.0004917] | 0.2057 | 0.7970 | 12/4 |
| R3_static | R1_static | -0.0006588 | [-0.0010, -0.0003097] | 0.0003662 | 0.0033 | 2/14 |
| R3_static | R2_static | -0.0008636 | [-0.0011, -0.0006324] | 3.052e-05 | 0.0004578 | 0/16 |
| R1_threshold | R0_threshold | 0.0002018 | [-4.392e-05, 0.0004756] | 0.1623 | 0.7970 | 6/10 |
| R2_threshold | R0_threshold | 0.000337 | [0.0001493, 0.0005471] | 0.0013 | 0.0100 | 12/4 |
| R3_threshold | R0_threshold | -0.000237 | [-0.0002777, -0.0001953] | 3.052e-05 | 0.0004578 | 0/16 |
| R2_threshold | R1_threshold | 0.0001352 | [-0.0001046, 0.000358] | 0.2807 | 0.7970 | 12/4 |
| R3_threshold | R1_threshold | -0.0004389 | [-0.000721, -0.0001879] | 0.0002441 | 0.0024 | 3/13 |
| R3_threshold | R2_threshold | -0.000574 | [-0.0007709, -0.0003947] | 3.052e-05 | 0.0004578 | 0/16 |
| R1_replay | R0_threshold | 0.0002028 | [-4.158e-05, 0.0004753] | 0.1594 | 0.7970 | 6/10 |
| R2_replay | R0_threshold | 0.0003363 | [0.0001487, 0.0005467] | 0.0013 | 0.0100 | 12/4 |
| R3_replay | R0_threshold | -0.0002345 | [-0.0002733, -0.0001943] | 3.052e-05 | 0.0004578 | 0/16 |

### scaling_oscillations

| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |
|---|---|---|---|---|---|---|
| R1_static | R0_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R2_static | R0_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R3_static | R0_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R2_static | R1_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R3_static | R1_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R3_static | R2_static | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R1_threshold | R0_threshold | -0.4906 | [-0.6782, -0.2969] | 0.0007324 | 0.0095 | 1/12 |
| R2_threshold | R0_threshold | -0.1156 | [-0.2437, -0.0125] | 0.0625 | 0.6875 | 2/7 |
| R3_threshold | R0_threshold | -0.6938 | [-0.8406, -0.5312] | 6.104e-05 | 0.0009155 | 0/15 |
| R2_threshold | R1_threshold | 0.3750 | [0.1750, 0.5719] | 0.0032 | 0.0381 | 11/3 |
| R3_threshold | R1_threshold | -0.2031 | [-0.4157, -0.0063] | 0.0820 | 0.8203 | 1/8 |
| R3_threshold | R2_threshold | -0.5781 | [-0.7656, -0.3656] | 0.0003662 | 0.0051 | 2/14 |
| R1_replay | R0_threshold | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R2_replay | R0_threshold | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |
| R3_replay | R0_threshold | 0.0000 | [0.0000, 0.0000] | 1.0000 | 1.0000 | 0/0 |

## Exploratory analyses

p99 log-ratio sensitivity (log(1.10) = 0.0953 is the descriptive counterpart of the +10 % margin):

* H1s: mean log ratio -0.3531, 95 % CI [-0.5716, -0.1585], p 0.0017
* H1t: mean log ratio -0.4435, 95 % CI [-0.7360, -0.1484], p 0.0108
* H2: mean log ratio 0.1279, 95 % CI [-0.0642, 0.3113], p 0.2067
* H3: mean log ratio -0.2443, 95 % CI [-0.4294, -0.0565], p 0.0209
* H4: mean log ratio -0.4414, 95 % CI [-0.7351, -0.1459], p 0.0112

Conditional fallback analysis (checkpoints with at least one ineligible original pick):

* H1s: 16 of 16 checkpoints, success-rate Delta 0.0078, one-sided p 0.0306
* H1t: 16 of 16 checkpoints, success-rate Delta 0.0069, one-sided p 0.0147
* H2: 16 of 16 checkpoints, success-rate Delta 0.0165, one-sided p 1.526e-05
* H3: 16 of 16 checkpoints, success-rate Delta -0.0014, one-sided p 0.6419
* H4: 16 of 16 checkpoints, success-rate Delta 0.0069, one-sided p 0.0147

## Per-checkpoint diagnostics (worker_failures)

| checkpoint | cell | ineligible-pick rate | fallback rate |
|---|---|---|---|
| routing_s40 | R0_static | 0.0711 | 0.0711 |
| routing_s40 | R0_threshold | 0.0402 | 0.0402 |
| routing_s40 | R1_static | 0.0684 | 0.0000 |
| routing_s40 | R1_threshold | 0.0398 | 0.0000 |
| routing_s40 | R1_replay | 0.0398 | 0.0000 |
| routing_s40 | R2_static | 0.0567 | 0.0000 |
| routing_s40 | R2_threshold | 0.0306 | 0.0000 |
| routing_s40 | R2_replay | 0.0308 | 0.0000 |
| routing_s40 | R3_static | 0.0801 | 0.0000 |
| routing_s40 | R3_threshold | 0.0405 | 0.0000 |
| routing_s40 | R3_replay | 0.0407 | 0.0000 |
| routing_s48 | R0_static | 0.0679 | 0.0679 |
| routing_s48 | R0_threshold | 0.0395 | 0.0395 |
| routing_s48 | R1_static | 0.0712 | 0.0000 |
| routing_s48 | R1_threshold | 0.0404 | 0.0000 |
| routing_s48 | R1_replay | 0.0404 | 0.0000 |
| routing_s48 | R2_static | 0.0648 | 0.0000 |
| routing_s48 | R2_threshold | 0.0391 | 0.0000 |
| routing_s48 | R2_replay | 0.0391 | 0.0000 |
| routing_s48 | R3_static | 0.0717 | 0.0000 |
| routing_s48 | R3_threshold | 0.0409 | 0.0000 |
| routing_s48 | R3_replay | 0.0409 | 0.0000 |
| routing_s56 | R0_static | 0.0190 | 0.0190 |
| routing_s56 | R0_threshold | 0.0124 | 0.0124 |
| routing_s56 | R1_static | 0.0193 | 0.0000 |
| routing_s56 | R1_threshold | 0.0121 | 0.0000 |
| routing_s56 | R1_replay | 0.0121 | 0.0000 |
| routing_s56 | R2_static | 0.0170 | 0.0000 |
| routing_s56 | R2_threshold | 0.0124 | 0.0000 |
| routing_s56 | R2_replay | 0.0124 | 0.0000 |
| routing_s56 | R3_static | 0.0170 | 0.0000 |
| routing_s56 | R3_threshold | 0.0089 | 0.0000 |
| routing_s56 | R3_replay | 0.0089 | 0.0000 |
| routing_s64 | R0_static | 0.0564 | 0.0564 |
| routing_s64 | R0_threshold | 0.0375 | 0.0375 |
| routing_s64 | R1_static | 0.0412 | 0.0000 |
| routing_s64 | R1_threshold | 0.0237 | 0.0000 |
| routing_s64 | R1_replay | 0.0238 | 0.0000 |
| routing_s64 | R2_static | 0.0509 | 0.0000 |
| routing_s64 | R2_threshold | 0.0336 | 0.0000 |
| routing_s64 | R2_replay | 0.0336 | 0.0000 |
| routing_s64 | R3_static | 0.0658 | 0.0000 |
| routing_s64 | R3_threshold | 0.0382 | 0.0000 |
| routing_s64 | R3_replay | 0.0382 | 0.0000 |
| routing_s72 | R0_static | 0.0881 | 0.0881 |
| routing_s72 | R0_threshold | 0.0422 | 0.0422 |
| routing_s72 | R1_static | 0.1021 | 0.0000 |
| routing_s72 | R1_threshold | 0.0430 | 0.0000 |
| routing_s72 | R1_replay | 0.0432 | 0.0000 |
| routing_s72 | R2_static | 0.0817 | 0.0000 |
| routing_s72 | R2_threshold | 0.0411 | 0.0000 |
| routing_s72 | R2_replay | 0.0411 | 0.0000 |
| routing_s72 | R3_static | 0.1010 | 0.0000 |
| routing_s72 | R3_threshold | 0.0426 | 0.0000 |
| routing_s72 | R3_replay | 0.0433 | 0.0000 |
| routing_s80 | R0_static | 0.0421 | 0.0421 |
| routing_s80 | R0_threshold | 0.0309 | 0.0309 |
| routing_s80 | R1_static | 0.0325 | 0.0000 |
| routing_s80 | R1_threshold | 0.0240 | 0.0000 |
| routing_s80 | R1_replay | 0.0240 | 0.0000 |
| routing_s80 | R2_static | 0.0397 | 0.0000 |
| routing_s80 | R2_threshold | 0.0293 | 0.0000 |
| routing_s80 | R2_replay | 0.0293 | 0.0000 |
| routing_s80 | R3_static | 0.0205 | 0.0000 |
| routing_s80 | R3_threshold | 0.0121 | 0.0000 |
| routing_s80 | R3_replay | 0.0121 | 0.0000 |
| routing_s88 | R0_static | 0.0580 | 0.0580 |
| routing_s88 | R0_threshold | 0.0342 | 0.0342 |
| routing_s88 | R1_static | 0.0613 | 0.0000 |
| routing_s88 | R1_threshold | 0.0353 | 0.0000 |
| routing_s88 | R1_replay | 0.0353 | 0.0000 |
| routing_s88 | R2_static | 0.0593 | 0.0000 |
| routing_s88 | R2_threshold | 0.0361 | 0.0000 |
| routing_s88 | R2_replay | 0.0361 | 0.0000 |
| routing_s88 | R3_static | 0.0673 | 0.0000 |
| routing_s88 | R3_threshold | 0.0328 | 0.0000 |
| routing_s88 | R3_replay | 0.0328 | 0.0000 |
| routing_s96 | R0_static | 0.0586 | 0.0586 |
| routing_s96 | R0_threshold | 0.0389 | 0.0389 |
| routing_s96 | R1_static | 0.0593 | 0.0000 |
| routing_s96 | R1_threshold | 0.0395 | 0.0000 |
| routing_s96 | R1_replay | 0.0395 | 0.0000 |
| routing_s96 | R2_static | 0.0581 | 0.0000 |
| routing_s96 | R2_threshold | 0.0391 | 0.0000 |
| routing_s96 | R2_replay | 0.0391 | 0.0000 |
| routing_s96 | R3_static | 0.0590 | 0.0000 |
| routing_s96 | R3_threshold | 0.0390 | 0.0000 |
| routing_s96 | R3_replay | 0.0390 | 0.0000 |
| routing_s104 | R0_static | 0.0231 | 0.0231 |
| routing_s104 | R0_threshold | 0.0146 | 0.0146 |
| routing_s104 | R1_static | 0.0232 | 0.0000 |
| routing_s104 | R1_threshold | 0.0146 | 0.0000 |
| routing_s104 | R1_replay | 0.0146 | 0.0000 |
| routing_s104 | R2_static | 0.0269 | 0.0000 |
| routing_s104 | R2_threshold | 0.0176 | 0.0000 |
| routing_s104 | R2_replay | 0.0176 | 0.0000 |
| routing_s104 | R3_static | 0.0256 | 0.0000 |
| routing_s104 | R3_threshold | 0.0162 | 0.0000 |
| routing_s104 | R3_replay | 0.0162 | 0.0000 |
| routing_s112 | R0_static | 0.0598 | 0.0598 |
| routing_s112 | R0_threshold | 0.0390 | 0.0390 |
| routing_s112 | R1_static | 0.0613 | 0.0000 |
| routing_s112 | R1_threshold | 0.0394 | 0.0000 |
| routing_s112 | R1_replay | 0.0394 | 0.0000 |
| routing_s112 | R2_static | 0.0585 | 0.0000 |
| routing_s112 | R2_threshold | 0.0389 | 0.0000 |
| routing_s112 | R2_replay | 0.0389 | 0.0000 |
| routing_s112 | R3_static | 0.0672 | 0.0000 |
| routing_s112 | R3_threshold | 0.0400 | 0.0000 |
| routing_s112 | R3_replay | 0.0400 | 0.0000 |
| routing_s120 | R0_static | 0.0582 | 0.0582 |
| routing_s120 | R0_threshold | 0.0370 | 0.0370 |
| routing_s120 | R1_static | 0.0601 | 0.0000 |
| routing_s120 | R1_threshold | 0.0379 | 0.0000 |
| routing_s120 | R1_replay | 0.0377 | 0.0000 |
| routing_s120 | R2_static | 0.0417 | 0.0000 |
| routing_s120 | R2_threshold | 0.0248 | 0.0000 |
| routing_s120 | R2_replay | 0.0248 | 0.0000 |
| routing_s120 | R3_static | 0.0667 | 0.0000 |
| routing_s120 | R3_threshold | 0.0383 | 0.0000 |
| routing_s120 | R3_replay | 0.0381 | 0.0000 |
| routing_s128 | R0_static | 0.0560 | 0.0560 |
| routing_s128 | R0_threshold | 0.0375 | 0.0375 |
| routing_s128 | R1_static | 0.0565 | 0.0000 |
| routing_s128 | R1_threshold | 0.0378 | 0.0000 |
| routing_s128 | R1_replay | 0.0378 | 0.0000 |
| routing_s128 | R2_static | 0.0553 | 0.0000 |
| routing_s128 | R2_threshold | 0.0376 | 0.0000 |
| routing_s128 | R2_replay | 0.0376 | 0.0000 |
| routing_s128 | R3_static | 0.0586 | 0.0000 |
| routing_s128 | R3_threshold | 0.0375 | 0.0000 |
| routing_s128 | R3_replay | 0.0375 | 0.0000 |
| routing_s136 | R0_static | 0.0579 | 0.0579 |
| routing_s136 | R0_threshold | 0.0379 | 0.0379 |
| routing_s136 | R1_static | 0.0577 | 0.0000 |
| routing_s136 | R1_threshold | 0.0379 | 0.0000 |
| routing_s136 | R1_replay | 0.0379 | 0.0000 |
| routing_s136 | R2_static | 0.0573 | 0.0000 |
| routing_s136 | R2_threshold | 0.0374 | 0.0000 |
| routing_s136 | R2_replay | 0.0374 | 0.0000 |
| routing_s136 | R3_static | 0.0636 | 0.0000 |
| routing_s136 | R3_threshold | 0.0386 | 0.0000 |
| routing_s136 | R3_replay | 0.0386 | 0.0000 |
| routing_s144 | R0_static | 0.0621 | 0.0621 |
| routing_s144 | R0_threshold | 0.0385 | 0.0385 |
| routing_s144 | R1_static | 0.0653 | 0.0000 |
| routing_s144 | R1_threshold | 0.0365 | 0.0000 |
| routing_s144 | R1_replay | 0.0365 | 0.0000 |
| routing_s144 | R2_static | 0.0604 | 0.0000 |
| routing_s144 | R2_threshold | 0.0385 | 0.0000 |
| routing_s144 | R2_replay | 0.0385 | 0.0000 |
| routing_s144 | R3_static | 0.0715 | 0.0000 |
| routing_s144 | R3_threshold | 0.0355 | 0.0000 |
| routing_s144 | R3_replay | 0.0355 | 0.0000 |
| routing_s152 | R0_static | 0.0624 | 0.0624 |
| routing_s152 | R0_threshold | 0.0388 | 0.0388 |
| routing_s152 | R1_static | 0.0690 | 0.0000 |
| routing_s152 | R1_threshold | 0.0396 | 0.0000 |
| routing_s152 | R1_replay | 0.0396 | 0.0000 |
| routing_s152 | R2_static | 0.0607 | 0.0000 |
| routing_s152 | R2_threshold | 0.0388 | 0.0000 |
| routing_s152 | R2_replay | 0.0388 | 0.0000 |
| routing_s152 | R3_static | 0.0797 | 0.0000 |
| routing_s152 | R3_threshold | 0.0398 | 0.0000 |
| routing_s152 | R3_replay | 0.0398 | 0.0000 |
| routing_s160 | R0_static | 0.0511 | 0.0511 |
| routing_s160 | R0_threshold | 0.0265 | 0.0265 |
| routing_s160 | R1_static | 0.0265 | 0.0000 |
| routing_s160 | R1_threshold | 0.0109 | 0.0000 |
| routing_s160 | R1_replay | 0.0109 | 0.0000 |
| routing_s160 | R2_static | 0.0318 | 0.0000 |
| routing_s160 | R2_threshold | 0.0122 | 0.0000 |
| routing_s160 | R2_replay | 0.0122 | 0.0000 |
| routing_s160 | R3_static | 0.0413 | 0.0000 |
| routing_s160 | R3_threshold | 0.0201 | 0.0000 |
| routing_s160 | R3_replay | 0.0201 | 0.0000 |
