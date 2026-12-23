"""Experiment runner: record schema, resumability, cache identity and aggregation outputs."""

import json

import pandas as pd
import pytest
import yaml

from evaluation.aggregate import aggregate_experiment
from evaluation.runner import read_records, run_experiment

REQUIRED_RECORD_KEYS = {
    "schema_version", "run_id", "timestamp_utc", "git", "experiment", "scenario", "scenario_hash", "strategy",
    "router", "scaler", "seeds", "checkpoints", "code_fingerprint", "sim_version", "trace_version",
    "metric_version", "python", "os", "trace_hash", "episode_key", "status", "metrics", "timeseries_5s",
    "latency_histogram", "events", "failure_schedule",
}


def _config(tmp_path, strategies=None, seeds=2):
    cfg = {
        "name": "unit",
        "scenarios": ["reference_lifecycle", "worker_failures"],
        "scenario_overrides": {"reference_lifecycle": {"duration_s": 120, "warmup_s": 20},
                               "worker_failures": {"duration_s": 200, "warmup_s": 20}},
        "evaluation_seeds": {"start": 0, "count": seeds},
        "checkpoints": {"routing": "models/ppo_v2.zip", "capacity": "models/ppo_capacity_v1.zip"},
        "strategies": strategies or {
            "ll_threshold": {"router": "least_loaded", "scaler": "threshold", "groups": ["ablation"]},
            "ppo_static": {"router": "ppo", "scaler": "static", "groups": ["routing"]},
        },
        "comparisons": [["ppo_static", "ll_threshold"]],
        "workers": 1,
    }
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def first_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("exp")
    cfg = _config(tmp)
    res = run_experiment(cfg, results_root=tmp / "results", log=lambda *_: None)
    return tmp, cfg, res


def test_run_writes_complete_records_and_manifest(first_run):
    tmp, cfg, res = first_run
    assert res["ok"] == 8 and res["errors"] == 0 and res["complete"]
    recs = read_records(res["episodes_path"])
    assert len(recs) == 8
    for r in recs:
        assert REQUIRED_RECORD_KEYS <= set(r), REQUIRED_RECORD_KEYS - set(r)
        assert set(r["seeds"]) == {"evaluation_seed", "workload_seed", "failure_seed", "provisioning_seed", "policy_seed"}
        assert "training_seed" in r["checkpoints"].get("routing", {"training_seed": None})
    manifest = json.loads(res["manifest_path"].read_text())
    assert manifest["complete"] and manifest["expected_episodes"] == 8
    assert manifest["episodes_file_sha256"]
    assert (res["episodes_path"].parent / "config" / "scenarios" / "worker_failures.yaml").exists()


def test_paired_strategies_share_trace_hash(first_run):
    _, _, res = first_run
    by = {}
    for r in read_records(res["episodes_path"]):
        by.setdefault((r["scenario"], r["seeds"]["evaluation_seed"]), set()).add(r["trace_hash"])
    assert all(len(v) == 1 for v in by.values())


def test_rerun_reuses_cache_without_new_records(first_run):
    tmp, cfg, res = first_run
    res2 = run_experiment(cfg, results_root=tmp / "results", log=lambda *_: None)
    assert res2["reused"] == 8 and res2["ok"] == 0
    assert len(read_records(res["episodes_path"])) == 8


def test_changed_strategy_invalidates_only_that_strategy(first_run):
    tmp, _, res = first_run
    cfg = _config(tmp, strategies={
        "ll_threshold": {"router": "least_loaded", "scaler": "threshold", "groups": ["ablation"],
                         "scaler_kwargs": {"scale_up_utilization": 0.6}},
        "ppo_static": {"router": "ppo", "scaler": "static", "groups": ["routing"]},
    })
    res3 = run_experiment(cfg, results_root=tmp / "results", log=lambda *_: None)
    assert res3["reused"] == 4 and res3["ok"] == 4  # stale ll_threshold records ignored, not reused
    agg = aggregate_experiment(cfg, results_root=tmp / "results")
    assert agg["summary_json"]["integrity"]["stale_records_ignored"] == 4
    assert agg["summary_json"]["integrity"]["ok_episodes"] == 8


def test_aggregation_outputs(first_run):
    tmp, cfg, _ = first_run
    agg = aggregate_experiment(_config(tmp), results_root=tmp / "results")
    out = agg["dirs"]["aggregated"]
    for f in ("episodes.csv", "summary.csv", "comparisons.csv", "pareto.csv", "summary.json"):
        assert (out / f).exists(), f
    eps = pd.read_csv(out / "episodes.csv")
    assert len(eps) == 8 and {"latency_p95_s", "successful_rps", "cost_total"} <= set(eps.columns)
    comps = pd.read_csv(out / "comparisons.csv")
    assert {"p_value", "p_holm", "diff_ci_low", "cohens_dz", "verdict"} <= set(comps.columns)
    assert (comps[comps.metric == "latency_p95_s"].n_pairs == 2).all()
    assert comps.verdict.notna().all()


def test_report_generation(first_run):
    from evaluation.report import write_report

    tmp, _, _ = first_run
    agg = aggregate_experiment(_config(tmp), results_root=tmp / "results")
    path = write_report(agg)
    text = path.read_text(encoding="utf-8")
    assert "Paired comparisons" in text and "simulated" in text
    assert (path.parent / "figures" / "latency.png").exists()
    assert (path.parent / "figures" / "pareto_cost_p95.png").exists()


def test_invalid_config_is_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"name": "x", "scenarios": [], "strategies": {"a": {"router": "random"}},
                                   "evaluation_seeds": [0]}))
    with pytest.raises(ValueError):
        run_experiment(bad, results_root=tmp_path, log=lambda *_: None)


def test_checkpoint_identity_v1_unchanged_v2_tracks_observation_code():
    """v1 checkpoint identity must stay the bare sha256 (keeps the main experiment's cache valid);
    v2 identity must also change when rl/sim_env.py (its observation builder) changes."""
    from evaluation.runner import checkpoint_identity, strategy_checkpoints

    assert checkpoint_identity({"sha256": "abc", "training": {}}) == "abc"
    v2 = checkpoint_identity({"sha256": "abc", "training": {"obs_version": "v2"}})
    assert v2.startswith("abc+") and len(v2) == len("abc+") + 16
    spec = {"router": "ppo", "scaler": "ppo", "routing_checkpoint": "r2"}
    assert strategy_checkpoints(spec) == ["r2", "capacity"]
    assert strategy_checkpoints({"router": "least_loaded", "scaler": "threshold"}) == []


def test_strategy_checkpoint_override_replaces_default():
    from evaluation.runner import strategy_checkpoints

    assert strategy_checkpoints({"router": "ppo", "scaler": "ppo", "routing_checkpoint": "r",
                                 "capacity_checkpoint": "c"}) == ["r", "c"]
    assert strategy_checkpoints({"router": "ppo", "scaler": "threshold"}) == ["routing"]


def test_plan_refuses_missing_or_unconfigured_checkpoints(tmp_path):
    """A checkpoint listed in a config is not assumed to exist."""
    from evaluation.runner import load_experiment, plan_experiment

    base = {"name": "t", "scenarios": ["traffic_burst"], "evaluation_seeds": {"start": 0, "count": 1},
            "strategies": {"p": {"router": "ppo", "scaler": "threshold", "routing_checkpoint": "cand"}}}
    cfg = tmp_path / "missing.yaml"
    cfg.write_text(yaml.safe_dump({**base, "checkpoints": {"cand": "models/candidates/does_not_exist.zip"}}))
    with pytest.raises(FileNotFoundError):
        plan_experiment(load_experiment(cfg))
    cfg2 = tmp_path / "unconfigured.yaml"
    cfg2.write_text(yaml.safe_dump({**base, "checkpoints": {"routing": "models/ppo_v2.zip"}}))
    with pytest.raises(ValueError, match="'cand' checkpoint"):
        plan_experiment(load_experiment(cfg2))


def test_preregistered_full_validation_config_cannot_run_with_missing_candidates(tmp_path, monkeypatch):
    """configs/experiments/candidates_validation.yaml (kept unchanged) names capacity s23 and the
    v1env control checkpoints, which were never trained; planning it must fail loudly.

    Portable: checkpoints resolve against an isolated temporary root, so the result does not
    depend on which candidate files exist in the working copy."""
    import zipfile
    from pathlib import Path

    import evaluation.runner as runner

    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "experiments" / "candidates_validation.yaml"
    ckpts = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["checkpoints"]
    untrained = ["capacity_s23", "capacity_v1env_s31", "capacity_v1env_s32", "capacity_v1env_s33"]
    assert set(untrained) <= set(ckpts), "pre-registered config must still name the untrained checkpoints"

    def place(key):
        f = tmp_path / ckpts[key]
        f.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(f, "w"):
            pass  # empty but valid zip: plan_experiment only hashes it and lists its entries

    fingerprint = runner.code_fingerprint()  # source files stay in the real repo
    monkeypatch.setattr(runner, "code_fingerprint", lambda: fingerprint)
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    for key in ckpts:
        if key not in untrained:
            place(key)
    exp = runner.load_experiment(cfg_path)

    # every untrained checkpoint is reported, one at a time, until none is missing
    for key in untrained:
        with pytest.raises(FileNotFoundError, match=Path(ckpts[key]).stem):
            runner.plan_experiment(exp)
        place(key)
    plan = runner.plan_experiment(exp)
    assert set(plan["checkpoints"]) == set(ckpts)


def test_manifest_run_records_full_provenance(tmp_path):
    """Each run entry attributes the run to exact code, config, checkpoints, lock and environment.
    Own run (the module fixture's results directory is reused and its config rewritten by other tests)."""
    import hashlib

    from evaluation.runner import FINGERPRINT_FILES, PROVENANCE_CODE_FILES, REPO_ROOT

    cfg = _config(tmp_path, strategies={"ppo_static": {"router": "ppo", "scaler": "static"}})
    res = run_experiment(cfg, results_root=tmp_path / "results", log=lambda *_: None)
    assert res["complete"] and res["errors"] == 0
    manifest = json.loads(res["manifest_path"].read_text())
    assert len(manifest["runs"]) == 1
    prov = manifest["runs"][0]["provenance"]
    assert len(prov["git_head"]) == 40 and prov["git_branch"]
    assert isinstance(prov["working_tree_dirty"], bool)
    assert prov["working_tree_dirty"] == bool(prov["tracked_changes"] or prov["untracked_files"])
    for rel in set(FINGERPRINT_FILES) | set(PROVENANCE_CODE_FILES):
        data = (REPO_ROOT / rel).read_bytes()
        assert prov["code_files"][rel]["sha256"] == hashlib.sha256(data).hexdigest(), rel
        assert prov["code_files"][rel]["sha256_lf"] == hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()
    assert "evaluation/runner.py" in prov["code_files"] and "rl/masked_router.py" in prov["code_files"]
    assert prov["experiment_config_file"]["sha256"] == hashlib.sha256(cfg.read_bytes()).hexdigest()
    assert prov["uv_lock"]["sha256"] == hashlib.sha256((REPO_ROOT / "uv.lock").read_bytes()).hexdigest()
    assert prov["checkpoints"]["routing"] == manifest["checkpoints"]["routing"]["sha256"]
    assert len(prov["masked_router_code_hash"]) == 16
    assert prov["evaluation_seeds"] == {"first": 0, "last": 1, "count": 2}
    assert prov["scenarios"] == ["reference_lifecycle", "worker_failures"]
    env = prov["environment"]
    assert env["python"] and {"numpy", "torch", "stable-baselines3", "gymnasium"} <= set(env["packages"])
