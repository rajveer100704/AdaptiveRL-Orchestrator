"""Policy regression gate: guardrails, safe rejection and promotion safety."""

import math
import shutil
from pathlib import Path

import pytest

from rl.pipeline import Guardrails, evaluate_guardrails, promote, run_regression_pipeline

ROOT = Path(__file__).resolve().parent.parent
BASE = {"latency_p95_s": 1.0, "latency_p99_s": 2.0, "success_rate": 0.99, "successful_rps": 30.0,
        "cost_total": 100.0, "request_failure_rate": 0.01, "scaling_oscillations": 1.0,
        "recovery_time_mean_s": 20.0}
SHORT = {s: {"duration_s": 150, "warmup_s": 20} for s in ("reference_lifecycle", "traffic_burst")}


def _check(cand):
    return {c["check"]: c["passed"] for c in evaluate_guardrails(BASE, cand, Guardrails())}


def test_identical_metrics_pass_every_guardrail():
    assert all(_check(dict(BASE)).values())


def test_lower_latency_bought_with_excess_cost_is_rejected():
    res = _check({**BASE, "latency_p95_s": 0.5, "cost_total": 180.0})
    assert res["p95_latency"] and not res["cost"]


def test_cost_savings_bought_with_dropped_requests_is_rejected():
    res = _check({**BASE, "cost_total": 60.0, "success_rate": 0.90, "successful_rps": 27.0})
    assert res["cost"] and not res["success_rate"] and not res["throughput"]


def test_oscillation_and_failure_regressions_are_rejected():
    res = _check({**BASE, "scaling_oscillations": 10.0, "request_failure_rate": 0.05, "recovery_time_mean_s": 40.0})
    assert not res["oscillations"] and not res["failure_rate"] and not res["recovery_time"]


def test_missing_or_nan_metric_rejects():
    res = evaluate_guardrails(BASE, {**BASE, "latency_p95_s": math.nan}, Guardrails())
    assert res == [res[0]] and not res[0]["passed"]


def test_unloadable_candidate_is_rejected(tmp_path):
    bad = tmp_path / "broken.zip"
    bad.write_bytes(b"not a zip")
    rec = run_regression_pipeline(ROOT / "models/ppo_capacity_v1.zip", bad, "capacity", ["reference_lifecycle"], [0])
    assert rec["decision"] == "REJECT" and "failed to load" in rec["reasons"][0]


def test_space_mismatch_is_rejected():
    rec = run_regression_pipeline(ROOT / "models/ppo_capacity_v1.zip", ROOT / "models/ppo_v2.zip", "capacity",
                                  ["reference_lifecycle"], [0])
    assert rec["decision"] == "REJECT"


def test_identical_candidate_passes_on_identical_traces():
    rec = run_regression_pipeline(ROOT / "models/ppo_capacity_v1.zip", ROOT / "models/ppo_capacity_v1.zip",
                                  "capacity", list(SHORT), [0, 1], scenario_overrides=SHORT)
    assert rec["decision"] == "PASS", rec["reasons"]
    for scen in SHORT:
        act, cand = rec["per_scenario"][scen]["active"], rec["per_scenario"][scen]["candidate"]
        assert all(act[k] == cand[k] or (math.isnan(act[k]) and math.isnan(cand[k])) for k in act)


def test_promotion_requires_pass_and_archives_previous(tmp_path):
    active = tmp_path / "active.zip"
    cand = tmp_path / "cand.zip"
    shutil.copy(ROOT / "models/ppo_capacity_v1.zip", active)
    shutil.copy(ROOT / "models/ppo_capacity_v1.zip", cand)
    with pytest.raises(RuntimeError):
        promote(cand, active, {"decision": "REJECT"})
    from rl.policies import sha256_file

    backup = promote(cand, active, {"decision": "PASS", "candidate_sha256": sha256_file(cand)})
    assert backup.exists() and backup.parent.name == "archive"
    with pytest.raises(RuntimeError):
        promote(cand, active, {"decision": "PASS", "candidate_sha256": "0" * 64})


def test_regression_report_is_strict_json():
    import json

    from rl.pipeline import _json_safe

    rec = {"a": float("nan"), "b": [1.0, float("inf")], "c": {"d": 2.5}}
    text = json.dumps(_json_safe(rec), allow_nan=False)
    assert json.loads(text) == {"a": None, "b": [1.0, None], "c": {"d": 2.5}}


CANDIDATES = Path(__file__).resolve().parent.parent / "models" / "candidates"


@pytest.mark.parametrize("kind,path,version", [
    ("routing", "models/ppo_v2.zip", "v1"),
    ("capacity", "models/ppo_capacity_v1.zip", "v1"),
    ("routing", "models/candidates/routing_sim_s11.zip", "v2"),
    ("capacity", "models/candidates/capacity_sim_s21.zip", "v2"),
])
def test_load_selects_adapter_by_observation_version(kind, path, version):
    """The obs version is read from the checkpoint first; a v2 checkpoint never reaches the v1 adapter."""
    from rl.pipeline import _load
    from rl.sim_env import obs_version

    p = Path(__file__).resolve().parent.parent / path
    if not p.exists():
        pytest.skip(f"{path} not present")
    pol = _load(kind, p)
    assert obs_version(pol) == version
    assert pol.obs_dim == (20 if version == "v2" else (15 if kind == "capacity" else 14))


def test_load_rejects_checkpoint_of_the_wrong_kind():
    from rl.pipeline import _load

    p = CANDIDATES / "routing_sim_s11.zip"
    if not p.exists():
        pytest.skip("candidate not present")
    with pytest.raises(ValueError):
        _load("capacity", p)


def test_regression_cli_uses_seed_start(monkeypatch, tmp_path):
    import rl.pipeline as pl

    seen = {}

    def fake(active, candidate, kind, scenarios, seeds):
        seen["seeds"] = list(seeds)
        return {"decision": "REJECT", "reasons": []}

    monkeypatch.setattr(pl, "run_regression_pipeline", fake)
    monkeypatch.setattr(pl, "REPORT_DIR", tmp_path)
    pl.main(["--candidate", "x.zip", "--seeds", "3", "--seed-start", "3000"])
    assert seen["seeds"] == [3000, 3001, 3002]


ROOT = Path(__file__).resolve().parent.parent
ORIG_ROUTING = ROOT / "models" / "ppo_v2.zip"


def test_unknown_kind_and_unloadable_active_are_rejected(tmp_path):
    rec = run_regression_pipeline(ORIG_ROUTING, ORIG_ROUTING, kind="hierarchical", seeds=range(1))
    assert rec["decision"] == "REJECT" and "unknown policy kind" in rec["reasons"][0]
    bad = tmp_path / "broken.zip"
    bad.write_bytes(b"not a zip")
    rec = run_regression_pipeline(bad, ORIG_ROUTING, kind="routing", seeds=range(1))
    assert rec["decision"] == "REJECT" and "active_sha256" not in rec
    assert "refusing to promote without a baseline" in rec["reasons"][0]


def test_evaluation_error_is_a_rejection_not_a_crash(monkeypatch):
    import rl.pipeline as pl

    def boom(*a, **k):
        raise RuntimeError("simulator exploded")

    monkeypatch.setattr(pl, "_episodes", boom)
    rec = pl.run_regression_pipeline(ORIG_ROUTING, ORIG_ROUTING, kind="routing", seeds=range(1))
    assert rec["decision"] == "REJECT" and "evaluation error: RuntimeError" in rec["reasons"][0]


@pytest.mark.parametrize("decision,expect_promoted,expect_exit", [("REJECT", False, 1), ("PASS", True, 0)])
def test_cli_promotes_only_on_pass(monkeypatch, tmp_path, decision, expect_promoted, expect_exit):
    import json

    import rl.pipeline as pl
    from rl.policies import sha256_file

    active, cand = tmp_path / "active.zip", tmp_path / "cand.zip"
    shutil.copy2(ORIG_ROUTING, active)
    shutil.copy2(ROOT / "models" / "ppo_capacity_v1.zip", cand)
    before = sha256_file(active)
    monkeypatch.setattr(pl, "run_regression_pipeline", lambda *a, **k: {
        "decision": decision, "reasons": [], "candidate_sha256": sha256_file(cand)})
    monkeypatch.setattr(pl, "REPORT_DIR", tmp_path / "reports")
    code = pl.main(["--active", str(active), "--candidate", str(cand), "--promote"])
    assert code == expect_exit
    rec = json.loads(next((tmp_path / "reports").glob("regression_*.json")).read_text(encoding="utf-8"))
    assert rec["promoted"] is expect_promoted
    assert (sha256_file(active) != before) is expect_promoted
    if expect_promoted:
        assert (tmp_path / "archive").exists() and sha256_file(active) == sha256_file(cand)
