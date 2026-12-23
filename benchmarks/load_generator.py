"""Simple closed-loop load generator for the live gateway (manual smoke testing).

Sends ``total_requests`` requests in waves of ``concurrency`` with model ids drawn from the
reference popularity distribution, using a seeded generator. For reproducible open-loop
benchmarks use ``benchmarks/evaluate_temporal.py``.

    python benchmarks/load_generator.py normal 100 --seed 0
"""

import argparse
import asyncio
import time

import httpx
import numpy as np

MODELS = ["model_tiny", "model_medium", "model_large", "default"]
ZIPF_PROBS = [0.5, 0.3, 0.1, 0.1]
GATEWAY_URL = "http://localhost:8000"
CONCURRENCY = {"burst": 100, "failure_storm": 20, "normal": 10}


async def send_request(client: httpx.AsyncClient, rng: np.random.Generator, policy: str):
    model = MODELS[int(rng.choice(len(MODELS), p=ZIPF_PROBS))]
    payload = {"payload": {"text": f"req-{int(rng.integers(1e6))}", "complexity": float(rng.uniform(0.1, 0.9)),
                           "model_name": model}, "model_name": model}
    start = time.time()
    try:
        response = await client.post(f"{GATEWAY_URL}/infer", json=payload, headers={"x-routing-policy": policy},
                                     timeout=10.0)
        return response.status_code, time.time() - start
    except Exception:
        return 0, time.time() - start


async def run_scenario(scenario: str, total_requests: int, seed: int = 0, policy: str = "ppo_v2"):
    rng = np.random.default_rng(seed)
    concurrency = CONCURRENCY.get(scenario, 10)
    print(f"Starting scenario: {scenario} ({total_requests} requests, concurrency {concurrency}, seed {seed})")
    latencies, successes = [], 0
    async with httpx.AsyncClient() as client:
        start_time = time.time()
        sent = 0
        while sent < total_requests:
            n = min(concurrency, total_requests - sent)
            results = await asyncio.gather(*[send_request(client, rng, policy) for _ in range(n)])
            sent += n
            for status, latency in results:
                if status == 200:
                    successes += 1
                    latencies.append(latency)
        total_time = time.time() - start_time
    lat = np.array(latencies)
    print("\n--- Load generator results (live, host dependent) ---")
    print(f"Successes: {successes}/{total_requests}")
    print(f"Successful throughput: {successes / total_time:.2f} req/s over {total_time:.1f}s")
    if lat.size:
        print(f"p50 / p95 latency of successes: {np.percentile(lat, 50) * 1000:.1f} / {np.percentile(lat, 95) * 1000:.1f} ms")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scenario", nargs="?", default="normal", choices=sorted(CONCURRENCY))
    p.add_argument("requests", nargs="?", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--policy", default="ppo_v2")
    a = p.parse_args()
    asyncio.run(run_scenario(a.scenario, a.requests, a.seed, a.policy))
