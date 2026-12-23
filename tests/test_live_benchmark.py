"""Live-benchmark metric summary (pure function; no Docker stack needed)."""

import pytest

from benchmarks.evaluate_temporal import live_metrics


def test_live_metrics_uses_completions_and_all_samples():
    samples = [{"sent_s": float(i), "http_status": 200, "outcome": "SUCCESS", "latency_s": 0.1 * (1 + i % 10),
                "cold_start": i % 2 == 0} for i in range(100)]
    samples += [{"sent_s": 50.5, "http_status": 503, "latency_s": 0.01},
                {"sent_s": 60.5, "http_status": 504, "latency_s": 5.0}]
    m = live_metrics(samples, duration_s=100.0, warmup_s=0.0)
    assert m["n_offered"] == 102 and m["n_success"] == 100
    assert m["n_http_503_backpressure"] == 1 and m["n_http_504_timeout"] == 1
    assert m["latency_p95_s"] == pytest.approx(1.0)
    # request sent at 99 s with 1.0 s latency completes after the window -> excluded from throughput
    assert m["successful_rps"] == pytest.approx(99 / 100)
    assert m["cache_hit_ratio"] == pytest.approx(0.5)


def test_live_metrics_empty():
    m = live_metrics([], 10.0)
    assert m["n_offered"] == 0 and m["latency_p95_s"] is None and m["success_rate"] is None
