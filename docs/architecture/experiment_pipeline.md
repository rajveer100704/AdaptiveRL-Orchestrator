# Experiment pipeline

```mermaid
flowchart LR
    cfg[configs/experiments/*.yaml<br/>scenarios, seeds, strategies,<br/>comparisons, checkpoints] --> plan[evaluation/runner.plan_experiment]
    scen[configs/scenarios/*.yaml<br/>deep-merged over _base.yaml] --> plan
    ckpt[models/*.zip<br/>sha256 recorded] --> plan
    plan --> key{episode key = sha256 of<br/>code fingerprint + scenario hash +<br/>seed + strategy + checkpoint hashes +<br/>package versions}
    key -- already in episodes.jsonl --> reuse[reuse cached record]
    key -- missing --> task[per scenario, seed:<br/>generate trace ONCE<br/>rl/scenarios.generate_trace]
    task --> replay[replay identical trace for<br/>every strategy<br/>rl/cluster_sim.ClusterSimulator]
    replay --> met[evaluation/metrics.compute_episode_metrics]
    met --> raw[(benchmarks/results/raw/EXP/<br/>episodes.jsonl - append only<br/>manifest.json)]
    reuse --> raw
    raw --> agg[evaluation/aggregate<br/>integrity checks: missing, errors,<br/>stale keys, trace-hash consistency]
    agg --> csv[(aggregated/EXP/<br/>episodes.csv, summary.csv,<br/>comparisons.csv, pareto.csv,<br/>summary.json)]
    csv --> rep[evaluation/report]
    rep --> out[(reports/EXP/report.md<br/>figures/*.png)]
```

Seeds: each `(scenario, evaluation_seed)` derives independent streams for workload, failures,
provisioning and policy randomness via `numpy.random.SeedSequence` (`rl/scenarios.derive_seeds`).
Changing a failure parameter therefore does not change the arrival process.

Commands: `python -m evaluation run|aggregate|report|all --config <yaml>`.
