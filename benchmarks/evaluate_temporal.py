"""Live benchmark against the running Docker stack (gateway + Redis + workers).

Replays a scenario trace from ``configs/scenarios`` (the same arrival process, model ids and
complexities the simulator uses for that scenario/seed) against ``POST /infer`` in real time,
with the routing policy selected through the ``x-routing-policy`` header.

Measurements are REAL wall-clock HTTP measurements of the local Docker deployment, labelled
``measurement_type: live_docker``. They are not comparable to simulated results and depend on
the host machine. Metric definitions follow ``evaluation/metrics.py`` (metrics-v1) for the
subset observable over HTTP: latency percentiles over *all* successful samples, throughput from
successful completions inside the window (never the configured arrival rate). No cost is
reported because no billing data exists for a local deployment.

Usage (stack running, see README)::

    python benchmarks/evaluate_temporal.py least_loaded_v1 --scenario traffic_burst --seed 0 --duration 120
    python benchmarks/evaluate_temporal.py ppo_v2 --scenario traffic_burst --seed 0 --duration 120 --docker-stats

Raw per-request samples and metrics are written to ``benchmarks/results/live/``; the historical
``benchmarks/results/<policy>_run.json`` files are never touched.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as _dt
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl.scenarios import MODEL_ORDER, generate_trace, load_scenario  # noqa: E402

GATEWAY_URL = "http://localhost:8000"
POLICIES = ("ppo_v2", "least_loaded_v1", "round_robin_v1", "random_v1", "cache_aware_v1", "static_v1")


def live_metrics(samples: list[dict], duration_s: float, warmup_s: float = 0.0) -> dict:
    """Summarise HTTP samples: cohort = requests sent in [warmup, duration)."""
    cohort = [s for s in samples if warmup_s <= s["sent_s"] < duration_s]
    ok = [s for s in cohort if s["http_status"] == 200 and s.get("outcome") == "SUCCESS"]
    lat = np.array([s["latency_s"] for s in ok], dtype=float)
    span = duration_s - warmup_s
    done_in_window = [s for s in ok if warmup_s <= s["sent_s"] + s["latency_s"] < duration_s]

    def pct(q: float) -> float | None:
        return float(np.percentile(lat, q)) if lat.size else None

    n = len(cohort)
    codes: dict[str, int] = {}
    for s in cohort:
        codes[str(s["http_status"])] = codes.get(str(s["http_status"]), 0) + 1
    return {
        "n_offered": n,
        "n_success": len(ok),
        "n_http_503_backpressure": codes.get("503", 0),
        "n_http_504_timeout": codes.get("504", 0),
        "n_client_error": codes.get("0", 0),
        "http_status_counts": codes,
        "success_rate": len(ok) / n if n else None,
        "latency_mean_s": float(lat.mean()) if lat.size else None,
        "latency_p50_s": pct(50),
        "latency_p95_s": pct(95),
        "latency_p99_s": pct(99),
        "offered_rps": n / span if span > 0 else None,
        "successful_rps": len(done_in_window) / span if span > 0 else None,
        "cache_hit_ratio": (sum(1 for s in ok if s.get("cold_start") is False) / len(ok)) if ok else None,
    }


async def _send(client, policy: str, payload: dict, t0: float, sent_s: float, out: list, sem: asyncio.Semaphore):
    async with sem:
        start = time.perf_counter()
        rec = {"sent_s": round(sent_s, 4), "scheduled_lag_s": round(start - t0 - sent_s, 4)}
        try:
            r = await client.post(f"{GATEWAY_URL}/infer", json=payload, headers={"x-routing-policy": policy},
                                  timeout=15.0)
            rec["http_status"] = r.status_code
            if r.status_code == 200:
                body = r.json()
                wr = body.get("worker_result") or {}
                rec["outcome"] = body.get("status")
                rec["queue"] = (body.get("routing") or {}).get("queue_name")
                rec["cold_start"] = wr.get("is_cold_start")
        except Exception as exc:  # connection errors, client timeouts
            rec["http_status"] = 0
            rec["error"] = type(exc).__name__
        rec["latency_s"] = round(time.perf_counter() - start, 5)
        out.append(rec)


def _docker_stats() -> list[dict]:
    try:
        res = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{json .}}"], capture_output=True,
                             text=True, timeout=20)
        return [json.loads(line) for line in res.stdout.splitlines() if line.strip()]
    except Exception:
        return []


async def run_temporal_benchmark(policy: str, scenario: str = "traffic_burst", seed: int = 0, duration_s: int = 120,
                                 warmup_s: int = 10, max_inflight: int = 400, docker_stats: bool = False,
                                 out_dir: Path = ROOT / "benchmarks" / "results" / "live") -> Path:
    import httpx

    from broker.redis_manager import redis_manager

    cfg = load_scenario(scenario, {"duration_s": max(duration_s, 2), "warmup_s": min(warmup_s, duration_s - 1)})
    trace = generate_trace(cfg, seed)
    print(f"Replaying {scenario} seed={seed}: {trace.n_requests} requests over {duration_s}s with policy {policy}")
    samples: list[dict] = []
    telemetry: list[dict] = []
    resources: list[dict] = []
    sem = asyncio.Semaphore(max_inflight)
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=max_inflight)) as client:
        t0 = time.perf_counter()
        tasks = []
        next_sample = 0.0
        for i in range(trace.n_requests):
            at = float(trace.arrival_s[i])
            while True:
                now = time.perf_counter() - t0
                if now >= next_sample:
                    try:
                        reg = await redis_manager.get_worker_registry()
                        depths = {q: await redis_manager.get_queue_depth(q)
                                  for q in ("queue_cpu", "queue_gpu", "queue_quantized")}
                        telemetry.append({"t": round(now, 2), "queue_depths": depths,
                                          "workers_by_state": _count_states(reg)})
                    except Exception as exc:
                        telemetry.append({"t": round(now, 2), "error": str(exc)})
                    if docker_stats and int(next_sample) % 15 == 0:
                        resources.append({"t": round(now, 2), "containers": _docker_stats()})
                    next_sample += 5.0
                if now >= at:
                    break
                await asyncio.sleep(min(at - now, 0.05))
            payload = {"payload": {"text": f"bench-{seed}-{i}", "complexity": float(trace.complexity[i]),
                                   "model_name": MODEL_ORDER[int(trace.model_idx[i])]},
                       "model_name": MODEL_ORDER[int(trace.model_idx[i])]}
            tasks.append(asyncio.create_task(_send(client, policy, payload, t0, at, samples, sem)))
        await asyncio.gather(*tasks)
    metrics = live_metrics(samples, float(duration_s), float(warmup_s))
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = out_dir / f"{policy}_{scenario}_seed{seed}_{stamp}.json"
    out.write_text(json.dumps({
        "measurement_type": "live_docker",
        "note": "Real HTTP measurements of the local Docker stack; host dependent; not comparable to simulation.",
        "policy": policy, "scenario": scenario, "seed": seed, "seeds": trace.seeds.as_dict(),
        "trace_hash": trace.trace_hash(), "duration_s": duration_s, "warmup_s": warmup_s,
        "timestamp_utc": stamp, "metrics": metrics, "telemetry_5s": telemetry,
        "docker_stats": resources, "samples": samples,
    }, indent=1), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Live benchmark saved to {out}")
    return out


def _count_states(registry: dict) -> dict:
    counts: dict[str, int] = {}
    for w in registry.values():
        counts[w.get("state", "?")] = counts.get(w.get("state", "?"), 0) + 1
    return counts


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policy", nargs="?", default="ppo_v2", choices=POLICIES)
    p.add_argument("--scenario", default="traffic_burst")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--duration", type=int, default=120)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--max-inflight", type=int, default=400)
    p.add_argument("--docker-stats", action="store_true", help="sample `docker stats` every 15 s (real usage)")
    args = p.parse_args(argv)
    asyncio.run(run_temporal_benchmark(args.policy, args.scenario, args.seed, args.duration, args.warmup,
                                       args.max_inflight, args.docker_stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
