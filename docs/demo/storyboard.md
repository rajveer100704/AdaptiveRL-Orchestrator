# Technical demo storyboard (about 4 minutes)

**Status: storyboard only. No video has been recorded.** During this work the Docker daemon was not
running and no screen recorder was configured, so scenes 3-6 (live stack) are scripted but
unverified. Scenes 1-2 and 7-10 use artifacts that exist in the repository now.

Every number quoted below comes from `benchmarks/results/aggregated/main/` (simulated). If you
re-run the experiment, re-read the numbers from the regenerated `benchmark_report.md` before recording.

## Preparation (not recorded)

```powershell
# Windows PowerShell (Linux/macOS: identical commands)
uv sync --python 3.11
uv run python -m evaluation all --config configs/experiments/main.yaml   # cached: completes immediately if unchanged
docker compose -f docker/docker-compose.yml up -d --build                 # needs Docker Desktop running
```

Open these tabs in order: README (GitHub render), `docs/architecture/hierarchical_control.md`,
Grafana http://localhost:3000, Jaeger http://localhost:16686, the timeseries figures under
`benchmarks/results/reports/main/figures/`, `configs/scenarios/traffic_burst.yaml`, and
`benchmarks/results/raw/main/manifest.json`.

Recording: OBS Studio (Display Capture, 1920x1080, 30 fps, MKV, remux to MP4), or the Windows Game
Bar (`Win+Alt+R`) for one window at a time. Save as `docs/demo/demo.mp4` only after recording;
do not commit a placeholder.

## Scenes

| # | time | show | narration (what the viewer sees and why it matters) |
|---|---|---|---|
| 1 | 0:00-0:25 | `docs/architecture/system.md` rendered | "A FastAPI gateway routes each request to one of three Redis Streams: cpu, gpu, quantized. A worker manager runs simulated workers, and an autoscaler pushes spawn and terminate commands. All results in this demo come from a separate deterministic simulator that uses the same decision code." |
| 2 | 0:25-0:50 | `docs/architecture/hierarchical_control.md` | "Two controllers at two time scales: a router per request and a capacity controller every second, limited by a 30-second spawn cooldown and a 45-second provisioning-plus-warm-up delay. Either can be a heuristic or a PPO checkpoint, which gives a 2x2 ablation." |
| 3 | 0:50-1:15 | Terminal: `uv run python benchmarks/evaluate_temporal.py least_loaded_v1 --scenario normal_nonstationary --duration 60`, then Grafana request rate and latency panels | "Normal traffic against the live stack. These are real HTTP measurements from my machine, labelled `live_docker`, and are never mixed with simulated numbers." *(unverified: stack not run)* |
| 4 | 1:15-1:40 | `uv run python benchmarks/evaluate_temporal.py ppo_v2 --scenario traffic_burst --duration 60`; Grafana routing-decisions panel by `target_queue` | "During a burst the PPO router sends almost everything to the GPU queue. Its routing decisions are visible per queue." *(unverified)* |
| 5 | 1:40-2:00 | Jaeger: one `/infer` trace | "The gateway injects the trace context into the stream message and the worker continues it; if the run shows it, `worker.process_task` appears under the gateway span." *(unverified: worker continuation has never been observed live; cut this line if the trace shows only gateway spans)* |
| 6 | 2:00-2:15 | `docker compose stop worker-manager`, then a request returning 504; restart it | "Kill the workers and the gateway times out after 5 seconds. Live failure injection is manual; the systematic failure experiments run in the simulator." *(unverified)* |
| 7 | 2:15-2:50 | `figures/timeseries_traffic_burst.png` and `timeseries_worker_failures.png` | "Simulated, averaged over 20 seeds. The threshold autoscaler reacts after each burst and oscillates (5.65 reversals per episode on average). The PPO capacity policy drops the GPU worker at t=0 and spawns up to ten CPU and ten quantized workers, whatever the load; note its collapse in the first minute, inside the excluded warm-up. When the whole GPU pool crashes at 300 s, PPO routing plus threshold scaling keeps sending traffic to the dead pool until heartbeats expire, and completions fall to almost zero." |
| 8 | 2:50-3:20 | `figures/timeseries_delayed_provisioning.png`, then `figures/pareto_cost_p95.png` | "With 75-second median provisioning and 20 % provisioning failures, early capacity matters. PPO capacity has the lowest p95 but costs 35 % more than threshold scaling here. The Pareto plot shows there is no free lunch: cache-aware routing on a fixed topology is on the front in three of four scenarios." |
| 9 | 3:20-3:45 | `benchmark_report.md` findings 1 and 4 | "The honest result: the shipped routing PPO does not beat least-loaded or cache-aware routing, and inside the hierarchy its choices are mostly overridden. The previous claims of a 42 % p95 reduction came from synthetic telemetry and were withdrawn." |
| 10 | 3:45-4:15 | `configs/experiments/main.yaml`, `configs/scenarios/worker_failures.yaml`, `raw/main/manifest.json` (code fingerprint, checkpoint sha256), one line of `episodes.jsonl` | "Everything is reproducible from configuration: 4 scenarios, 20 seeds, 9 strategies, one trace per seed replayed for every strategy. Each record carries its seeds, trace hash and checkpoint hashes, and a re-run recomputes only what changed." |

## Checks before publishing a recording

* Every on-screen number matches `benchmarks/results/aggregated/main/summary.csv`.
* Live (`live_docker`) and simulated figures are never shown side by side as if they were comparable.
* Scenes marked *unverified* were actually performed; otherwise cut them.
