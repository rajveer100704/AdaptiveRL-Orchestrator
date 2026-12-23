"""Pre-registered candidate selection rule (evaluation/select_candidates.py)."""

import pandas as pd

from evaluation.select_candidates import candidate_strategies, guardrail_table, rank
from rl.pipeline import GATED_METRICS


def _rows(strategy, router, scaler, cost, success, p95, scen="s"):
    base = {m: 1.0 for m in GATED_METRICS}
    base.update(scenario=scen, seed=0, strategy=strategy, router=router, scaler=scaler, cost_total=cost,
                success_rate=success, latency_p95_s=p95, latency_p99_s=p95, n_offered=1000,
                n_success=int(success * 1000), successful_rps=success, request_failure_rate=0.0,
                scaling_oscillations=0.0)
    return base


def test_originals_are_reported_but_never_selected():
    cfg = {"strategies": {"ll_threshold": {"router": "least_loaded", "scaler": "threshold"},
                          "ll_ppo_capacity": {"router": "least_loaded", "scaler": "ppo"},
                          "cap_a": {"router": "least_loaded", "scaler": "ppo", "capacity_checkpoint": "a"},
                          "cap_b": {"router": "least_loaded", "scaler": "ppo", "capacity_checkpoint": "b"},
                          "rt_a": {"router": "ppo", "scaler": "threshold", "routing_checkpoint": "ra"},
                          "rt_b": {"router": "ppo", "scaler": "threshold", "routing_checkpoint": "rb"}}}
    df = pd.DataFrame([
        _rows("ll_threshold", "least_loaded", "threshold", 100, 0.97, 1.0),
        _rows("ll_ppo_capacity", "least_loaded", "ppo", 50, 0.99, 0.5),     # best J, but an original
        _rows("cap_a", "least_loaded", "ppo", 120, 0.99, 0.4),              # J = 120.5
        _rows("cap_b", "least_loaded", "ppo", 110, 0.90, 0.9),              # J = 115.0 -> selected
        _rows("rt_a", "ppo", "threshold", 100, 0.9805, 0.5),                # same 0.1 pp bucket as rt_b
        _rows("rt_b", "ppo", "threshold", 100, 0.9801, 0.3),                # lower p95 -> selected
    ])
    cands = candidate_strategies(cfg)
    assert cands == {"cap_a", "cap_b", "rt_a", "rt_b"}
    res = rank(df, cands)
    assert res["selected_capacity"] == "cap_b"
    assert res["selected_routing"] == "rt_b"
    assert res["capacity_ranking"][0]["strategy"] == "ll_ppo_capacity"  # still reported


def test_guardrails_flag_overprovisioning_and_reliability_loss():
    df = pd.DataFrame([_rows("ref", "least_loaded", "threshold", 100, 0.97, 1.0),
                       _rows("costly", "least_loaded", "ppo", 200, 0.99, 0.5),
                       _rows("unreliable", "least_loaded", "ppo", 50, 0.90, 1.0)])
    costly = guardrail_table(df, "costly", "ref")
    assert not costly["passed_all"] and any(f.startswith("cost") for f in costly["per_scenario"]["s"]["failed"])
    bad = guardrail_table(df, "unreliable", "ref")
    assert any(f.startswith("success_rate") for f in bad["per_scenario"]["s"]["failed"])


def test_recorded_validation_decision_is_reproducible(tmp_path):
    """Re-applies the selector to a copy of the recorded validation episodes: the recorded choice
    (s13 routing, s22 capacity) and both guardrail rejections must come out unchanged."""
    import json
    import shutil
    from pathlib import Path

    import pytest

    from evaluation.select_candidates import main

    src = Path(__file__).resolve().parent.parent / "benchmarks" / "results" / "aggregated" / "candidates_validation_partial"
    if not (src / "episodes.csv").exists():
        pytest.skip("validation results not present")
    dst = tmp_path / "aggregated" / "candidates_validation_partial"
    dst.mkdir(parents=True)
    shutil.copy2(src / "episodes.csv", dst / "episodes.csv")
    assert main(["--experiment", "candidates_validation_partial", "--results-root", str(tmp_path)]) == 0
    res = json.loads((dst / "selection.json").read_text(encoding="utf-8"))
    assert res["selected_routing"] == "ppo_threshold_s13"
    assert res["selected_capacity"] == "ll_ppocap_s22"
    assert "ll_ppo_capacity" not in res["candidates"] and "ppo_threshold" not in res["candidates"]
    for s in ("ppo_threshold_s13", "ll_ppocap_s22"):
        assert not res["guardrails"][s]["vs_active"]["passed_all"]
        assert not res["guardrails"][s]["vs_ll_threshold"]["passed_all"]
    assert json.loads((src / "selection.json").read_text(encoding="utf-8"))["selected_capacity"] == "ll_ppocap_s22"
