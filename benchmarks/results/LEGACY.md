# Legacy result files: synthetic, not measurements

| file | produced by | status |
|---|---|---|
| `ppo_v2_run.json` | `benchmarks/simulate_telemetry.py` | **synthetic**: PPO warm-hit ratio hard-coded around 0.85, latency derived from it |
| `least_loaded_v1_run.json` | `benchmarks/simulate_telemetry.py` | **synthetic**: warm-hit ratio hard-coded around 0.28 |
| `verification_report.md` | `benchmarks/verify_platform.py` from the two files above | **synthetic**; checklist lines are hard-coded strings |

Verified on 2026-12-14 by regenerating the JSON files in a scratch directory and comparing them with
the committed copies (semantically identical). The files are kept unchanged for provenance. Do not
cite them.

Reproducible results are written by `python -m evaluation` to `raw/`, `aggregated/` and `reports/`
in this directory; see `benchmark_report.md` at the repository root. Live Docker measurements, if
taken, go to `live/` and are labelled `measurement_type: live_docker`.
