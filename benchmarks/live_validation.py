"""End-to-end validation of the live Docker stack. Every check records the evidence it saw.

Prerequisite: ``docker compose -f docker/docker-compose.yml up -d`` (gateway :8000, Redis :6379,
Prometheus :9090, Grafana :3000, Jaeger :16686).

    python benchmarks/live_validation.py            # all checks, ~4 minutes
    python benchmarks/live_validation.py --skip-failure

Writes ``benchmarks/results/live/validation_<UTC>.json`` (measurement_type: live_docker).
The failure check stops and restarts the ``worker-manager`` compose service of THIS project only.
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
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = ["docker", "compose", "-f", str(ROOT / "docker" / "docker-compose.yml")]
GW, PROM, GRAFANA, JAEGER = "http://localhost:8000", "http://localhost:9090", "http://localhost:3000", "http://localhost:16686"
POLICIES = ["least_loaded_v1", "round_robin_v1", "random_v1", "cache_aware_v1", "static_v1", "ppo_v2"]
MODELS = ["model_tiny", "model_medium", "model_large", "default"]


def redis_client():
    import redis

    return redis.Redis(host="localhost", port=6379, decode_responses=True)


def registry_and_heartbeats() -> dict[str, Any]:
    r = redis_client()
    reg = {k: json.loads(v) for k, v in r.hgetall("worker_registry").items()}
    hbs = {k: json.loads(v) for k, v in r.hgetall("worker_heartbeats").items()}
    now = _dt.datetime.now(_dt.timezone.utc)
    ages = {}
    for k, hb in hbs.items():
        ts = _dt.datetime.fromisoformat(str(hb["timestamp"]).replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=_dt.timezone.utc)
        ages[k] = round((now - ts).total_seconds(), 1)
    states: dict[str, int] = {}
    for w in reg.values():
        key = f"{w['pool']}:{w['state']}"
        states[key] = states.get(key, 0) + 1
    return {"registry_states": states, "heartbeat_age_s": ages, "n_registered": len(reg), "n_heartbeats": len(hbs)}


def queue_backlog() -> dict[str, int]:
    r = redis_client()
    out = {}
    for q in ("queue_cpu", "queue_gpu", "queue_quantized"):
        try:
            g = r.xinfo_groups(q)
            out[q] = int((g[0].get("lag") or 0) + g[0].get("pending", 0)) if g else 0
        except Exception:
            out[q] = 0
    return out


async def send(client: httpx.AsyncClient, policy: str, i: int, complexity: float = 0.5) -> dict[str, Any]:
    model = MODELS[i % len(MODELS)]
    t0 = time.perf_counter()
    try:
        r = await client.post(f"{GW}/infer", headers={"x-routing-policy": policy}, timeout=15.0,
                              json={"payload": {"text": f"v{i}", "complexity": complexity}, "model_name": model})
        body = r.json() if r.status_code == 200 else {}
        return {"status": r.status_code, "latency_s": time.perf_counter() - t0,
                "queue": (body.get("routing") or {}).get("queue_name"),
                "outcome": body.get("status"), "trace_header": r.headers.get("traceparent")}
    except Exception as exc:
        return {"status": 0, "latency_s": time.perf_counter() - t0, "error": type(exc).__name__}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    codes: dict[str, int] = {}
    for x in rows:
        codes[str(x["status"])] = codes.get(str(x["status"]), 0) + 1
    ok = sorted(x["latency_s"] for x in rows if x["status"] == 200)
    queues: dict[str, int] = {}
    for x in rows:
        if x.get("queue"):
            queues[x["queue"]] = queues.get(x["queue"], 0) + 1
    def p(q: float) -> float | None:
        return round(ok[min(len(ok) - 1, int(q * len(ok)))], 3) if ok else None

    return {"n": len(rows), "status_counts": codes, "success_rate": round(len(ok) / max(1, len(rows)), 4),
            "latency_p50_s": p(0.5), "latency_p95_s": p(0.95), "queues": queues}


async def wave(policy: str, n: int, concurrency: int, offset: int = 0) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=concurrency)) as c:
        async def one(i):
            async with sem:
                return await send(c, policy, offset + i, complexity=0.2 + 0.6 * ((i * 7) % 10) / 10)
        return list(await asyncio.gather(*[one(i) for i in range(n)]))


def wait_for(pred, timeout_s: float, interval_s: float = 2.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            v = pred()
            if v:
                return round(time.time() - t0, 1), v
        except Exception:
            pass
        time.sleep(interval_s)
    return None, None


def active_pools() -> set[str]:
    reg = registry_and_heartbeats()["registry_states"]
    return {k.split(":")[0] for k, v in reg.items() if k.endswith(":ACTIVE") and v > 0}


def check_observability(trace_wait_s: float = 20.0) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with httpx.Client(timeout=10) as c:
        up = c.get(f"{PROM}/api/v1/query", params={"query": "up"}).json()
        out["prometheus_targets_up"] = {r["metric"].get("job"): r["value"][1] for r in up["data"]["result"]}
        req = c.get(f"{PROM}/api/v1/query", params={"query": "sum(gateway_requests_total)"}).json()
        out["prometheus_gateway_requests_total"] = [r["value"][1] for r in req["data"]["result"]]
        dec = c.get(f"{PROM}/api/v1/query",
                    params={"query": "sum by (policy_version) (gateway_routing_decisions_total)"}).json()
        out["prometheus_routing_decisions"] = {r["metric"].get("policy_version"): r["value"][1]
                                               for r in dec["data"]["result"]}
        out["grafana_health"] = c.get(f"{GRAFANA}/api/health").json()
        try:
            out["grafana_datasources"] = [d["name"] for d in c.get(f"{GRAFANA}/api/datasources").json()]
        except Exception as exc:
            out["grafana_datasources"] = f"unavailable: {exc}"
        time.sleep(trace_wait_s)  # BatchSpanProcessor export delay
        services = c.get(f"{JAEGER}/api/services").json().get("data") or []
        out["jaeger_services"] = services
        traces = c.get(f"{JAEGER}/api/traces", params={"service": "gateway", "limit": 50, "lookback": "1h"}).json()
        data = traces.get("data") or []
        joined = 0
        for t in data:
            svc = {p["serviceName"] for p in t["processes"].values()}
            ops = {s["operationName"] for s in t["spans"]}
            if "worker.process_task" in ops or any("worker" in s for s in svc):
                joined += 1
        out["jaeger_gateway_traces_sampled"] = len(data)
        out["jaeger_traces_with_worker_span"] = joined
        if data:
            t = data[0]
            out["example_trace"] = {"trace_id": t["traceID"],
                                    "spans": sorted({(t["processes"][s["processID"]]["serviceName"], s["operationName"])
                                                     for s in t["spans"]})}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-failure", action="store_true")
    args = ap.parse_args(argv)
    ev: dict[str, Any] = {"measurement_type": "live_docker",
                          "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(), "checks": {}}
    checks = ev["checks"]

    with httpx.Client(timeout=10) as c:
        checks["gateway_health"] = c.get(f"{GW}/health").json()
    secs, pools = wait_for(lambda: active_pools() if len(active_pools()) == 3 else None, 120)
    checks["workers_active"] = {"seconds_waited": secs, "pools": sorted(pools or []), **registry_and_heartbeats()}

    checks["requests_per_policy"] = {}
    for pol in POLICIES:
        checks["requests_per_policy"][pol] = summarize(asyncio.run(wave(pol, 40, 8)))
    checks["backlog_after_requests"] = queue_backlog()

    t0 = time.time()
    burst = asyncio.run(wave("least_loaded_v1", 600, 150, offset=10_000))
    checks["burst_600_requests_concurrency_150"] = {**summarize(burst), "wall_s": round(time.time() - t0, 1)}
    secs, _ = wait_for(lambda: sum(queue_backlog().values()) == 0, 60, 1)
    checks["burst_queue_drained_after_s"] = secs

    if not args.skip_failure:
        fail: dict[str, Any] = {}

        async def during_outage():
            async with httpx.AsyncClient() as c:
                return list(await asyncio.gather(*[send(c, "least_loaded_v1", 20_000 + i) for i in range(20)]))

        subprocess.run(COMPOSE + ["stop", "worker-manager"], check=True, capture_output=True)
        fail["stopped_at"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
        fail["requests_during_outage"] = summarize(asyncio.run(during_outage()))
        fail["backlog_during_outage"] = queue_backlog()
        secs, _ = wait_for(lambda: len(registry_and_heartbeats()["heartbeat_age_s"]) and
                           min(registry_and_heartbeats()["heartbeat_age_s"].values()) > 15, 40)
        fail["heartbeats_stale_after_s"] = secs
        subprocess.run(COMPOSE + ["start", "worker-manager"], check=True, capture_output=True)
        t_restart = time.time()
        secs, _ = wait_for(lambda: len(active_pools()) == 3, 150)
        fail["all_pools_active_again_after_s"] = secs
        fail["registry_after_restart"] = registry_and_heartbeats()
        fail["requests_after_recovery"] = summarize(asyncio.run(wave("least_loaded_v1", 60, 10, offset=30_000)))
        secs, backlog = wait_for(lambda: (lambda b: b if sum(b.values()) == 0 else None)(queue_backlog()), 90, 2)
        fail["backlog_drained_after_restart_s"] = None if secs is None else round(time.time() - t_restart, 1)
        fail["backlog_final"] = queue_backlog()
        dlq = {}
        r = redis_client()
        for q in ("queue_cpu", "queue_gpu", "queue_quantized"):
            try:
                dlq[q] = int(r.xlen(f"{q}_dlq"))
            except Exception:
                dlq[q] = 0
        fail["dlq_lengths"] = dlq
        checks["worker_manager_failure_and_recovery"] = fail

    checks["observability"] = check_observability()
    out_dir = ROOT / "benchmarks" / "results" / "live"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"validation_{_dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    out.write_text(json.dumps(ev, indent=1, default=str), encoding="utf-8")
    print(json.dumps(ev, indent=1, default=str)[:6000])
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
