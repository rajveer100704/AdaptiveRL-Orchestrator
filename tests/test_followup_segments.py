"""Segmented follow-up execution: strategy subsets, replay sources across segments, registered run
guards (disk, G3 structural rule) at record boundaries, and the segment plan of the follow-up configs."""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

import evaluation.runner as runner
from evaluation.cli import main as cli_main
from evaluation.runner import load_experiment, plan_experiment, read_records, run_experiment, structural_violation

ROOT = Path(__file__).resolve().parent.parent
WF = {"duration_s": 360, "warmup_s": 20}

_spec = importlib.util.spec_from_file_location("run_followup_segments", ROOT / "scripts" / "run_followup_segments.py")
assert _spec and _spec.loader
segs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(segs)


def _cfg(tmp_path, strategies, name="segunit", seeds=1, scenarios=("reference_lifecycle", "worker_failures")):
    cfg = {
        "name": name,
        "scenarios": list(scenarios),
        "scenario_overrides": {"reference_lifecycle": {"duration_s": 120, "warmup_s": 20},
                               "worker_failures": dict(WF)},
        "evaluation_seeds": {"start": 0, "count": seeds},
        "checkpoints": {"routing": "models/candidates/routing_sim_s13.zip"},
        "strategies": strategies,
        "workers": 1,
    }
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


QUIET = {"log": lambda *_: None}


# ------------------------------------------------------------------------- strategy subsets
def test_subset_runs_and_replay_resolves_its_source_in_a_later_segment(tmp_path):
    strategies = {
        "ll_static": {"router": "least_loaded", "scaler": "static"},
        "r0_threshold": {"router": "ppo_r0", "scaler": "threshold", "scenarios": ["worker_failures"]},
        "r1_replay": {"router": "ppo_rank", "scaler": "replay", "replay_source": "r0_threshold",
                      "scenarios": ["worker_failures"]},
    }
    cfg = _cfg(tmp_path, strategies)
    root = tmp_path / "results"
    plan = plan_experiment(load_experiment(cfg))

    first = run_experiment(cfg, results_root=root, only_strategies=["r0_threshold"], **QUIET)
    assert first["ok"] == 1 and first["errors"] == 0 and first["complete"] and not first["experiment_complete"]
    assert first["status"] == "complete" and not first["stopped"]
    recs = read_records(first["episodes_path"])
    assert [r["strategy"] for r in recs] == ["r0_threshold"]
    assert recs[0]["episode_key"] == plan["keys"][("worker_failures", 0, "r0_threshold")]  # same key as a full run
    manifest = json.loads(first["manifest_path"].read_text())
    run = manifest["runs"][-1]
    assert run["run_id"] == first["run_id"] and run["status"] == "complete"
    assert run["only_strategies"] == ["r0_threshold"] and run["episodes_expected_in_run"] == 1
    assert manifest["expected_episodes"] == 4 and not manifest["complete"]  # experiment-level view unchanged

    # replay segment: its source is not in the subset and comes from the cached record's sidecar
    second = run_experiment(cfg, results_root=root, only_strategies=["r1_replay"], **QUIET)
    assert second["ok"] == 1 and second["errors"] == 0 and second["reused"] == 0 and second["complete"]
    assert second["run_id"] != first["run_id"]
    recs = read_records(second["episodes_path"])
    rep = recs[-1]
    assert rep["strategy"] == "r1_replay" and rep["status"] == "ok"
    assert rep["replay_source_key"] == recs[0]["episode_key"]
    assert rep["episode_key"] == plan["keys"][("worker_failures", 0, "r1_replay")]
    assert rep["instrumentation"]["replay"]["actions_match_source"]

    # last segment completes the experiment; a full rerun reuses everything
    third = run_experiment(cfg, results_root=root, only_strategies=["ll_static"], **QUIET)
    assert third["ok"] == 2 and third["experiment_complete"]
    full = run_experiment(cfg, results_root=root, **QUIET)
    assert full["ok"] == 0 and full["reused"] == 4 and full["complete"]
    assert "only_strategies" not in json.loads(full["manifest_path"].read_text())["runs"][-1]


def test_unknown_subset_strategy_is_rejected(tmp_path):
    cfg = _cfg(tmp_path, {"ll_static": {"router": "least_loaded", "scaler": "static"}},
               scenarios=("reference_lifecycle",))
    with pytest.raises(ValueError, match="only_strategies"):
        run_experiment(cfg, results_root=tmp_path / "results", only_strategies=["nope"], **QUIET)


# ------------------------------------------------------------------------- guards
def test_disk_guard_stops_at_a_record_boundary(tmp_path, monkeypatch):
    free = iter([10.0, 1.0])  # before task 1: fine; before task 2: below 1.5 GB
    monkeypatch.setattr(runner, "free_disk_gb", lambda _path: next(free))
    cfg = _cfg(tmp_path, {"ll_static": {"router": "least_loaded", "scaler": "static"},
                          "ll_threshold": {"router": "least_loaded", "scaler": "threshold"}},
               seeds=3, scenarios=("reference_lifecycle",))
    res = run_experiment(cfg, results_root=tmp_path / "results", **QUIET)
    assert res["stopped"] and res["status"] == "stopped_disk_guard" and not res["complete"]
    recs = read_records(res["episodes_path"])  # every line parses: complete records only
    assert len(recs) == 2 and {r["seeds"]["evaluation_seed"] for r in recs} == {0}
    assert all(r["status"] == "ok" and "metrics" in r for r in recs)
    run = json.loads(res["manifest_path"].read_text())["runs"][-1]
    assert run["status"] == "stopped_disk_guard" and run["stop"]["free_disk_gb"] == 1.0
    assert run["episodes_run_ok"] == 2

    monkeypatch.setattr(runner, "free_disk_gb", lambda _path: 1.0)  # no room at start: nothing runs
    res2 = run_experiment(cfg, results_root=tmp_path / "results", **QUIET)
    assert res2["status"] == "stopped_disk_guard" and res2["ok"] == 0
    assert len(read_records(res["episodes_path"])) == 2


def test_external_stop_check_is_honoured_between_tasks(tmp_path):
    calls = []

    def check():
        calls.append(1)
        return "stopped_external" if len(calls) > 1 else None

    cfg = _cfg(tmp_path, {"ll_static": {"router": "least_loaded", "scaler": "static"}},
               seeds=3, scenarios=("reference_lifecycle",))
    res = run_experiment(cfg, results_root=tmp_path / "results", stop_check=check, **QUIET)
    assert res["status"] == "stopped_external" and res["ok"] == 1


def _inflate_ineligible(monkeypatch):
    import rl.fallback_routers as fr

    real = fr.FallbackPPORouter.episode_log

    def patched(self, res):
        log, arrays = real(self, res)
        return {**log, "n_orig_ineligible": 7}, arrays

    monkeypatch.setattr(fr.FallbackPPORouter, "episode_log", patched)


def test_structural_violation_writes_the_record_then_stops(tmp_path, monkeypatch):
    _inflate_ineligible(monkeypatch)
    cfg = _cfg(tmp_path, {"r0_static": {"router": "ppo_r0", "scaler": "static"}},
               seeds=3, scenarios=("reference_lifecycle",))
    res = run_experiment(cfg, results_root=tmp_path / "results", **QUIET)
    assert res["stopped"] and res["status"] == "stopped_structural_violation"
    recs = read_records(res["episodes_path"])
    assert len(recs) == 1 and recs[0]["status"] == "ok" and recs[0]["instrumentation"]["n_orig_ineligible"] == 7
    run = json.loads(res["manifest_path"].read_text())["runs"][-1]
    assert run["status"] == "stopped_structural_violation"
    assert run["structural_violation_keys"] == [recs[0]["episode_key"]]
    assert run["structural_violations"][0]["scenario"] == "reference_lifecycle"

    # the CLI exits non-zero on a guard stop (and the stop can be switched off explicitly)
    assert cli_main(["run", "--config", str(cfg), "--results-root", str(tmp_path / "results")]) == 3
    assert cli_main(["run", "--config", str(cfg), "--results-root", str(tmp_path / "cli2"),
                     "--no-structural-stop"]) == 0
    assert len(read_records(tmp_path / "cli2" / "raw" / "segunit" / "episodes.jsonl")) == 3


def test_structural_rule_scope():
    spec = {"router": "ppo_rank", "scaler": "static"}
    ok = {"episode_key": "k", "status": "ok", "strategy": "x", "seeds": {"evaluation_seed": 1},
          "instrumentation": {"n_orig_ineligible": 0, "min_eligible_pool_count": 3}}
    assert structural_violation(ok, spec, "traffic_burst") is None
    few = json.loads(json.dumps(ok))
    few["instrumentation"]["min_eligible_pool_count"] = 2
    assert structural_violation(few, spec, "traffic_burst")["min_eligible_pool_count"] == 2
    inel = json.loads(json.dumps(ok))
    inel["instrumentation"]["n_orig_ineligible"] = 1
    assert structural_violation(inel, spec, "normal_nonstationary")["evaluation_seed"] == 1
    assert structural_violation(inel, spec, "worker_failures") is None  # registered exemption
    assert structural_violation(inel, {"router": "least_loaded", "scaler": "static"}, "traffic_burst") is None
    assert structural_violation({**inel, "status": "error"}, spec, "traffic_burst") is None
    none = json.loads(json.dumps(ok))
    none["instrumentation"]["min_eligible_pool_count"] = None  # no decisions
    assert structural_violation(none, spec, "traffic_burst") is None


# ------------------------------------------------------------------------- segment plan
def _holdout_like() -> dict:
    strategies = {}
    for seed in (48, 40, 104):  # config order deliberately not seed order
        for arm, router in (("r0", "ppo_r0"), ("r1", "ppo_rank")):
            for cap in ("static", "threshold"):
                strategies[f"s{seed}_{arm}_{cap}"] = {"router": router, "routing_checkpoint": f"routing_s{seed}",
                                                      "scaler": cap, "groups": [arm, cap, f"s{seed}"]}
        strategies[f"s{seed}_r1_replay"] = {"router": "ppo_rank", "routing_checkpoint": f"routing_s{seed}",
                                            "scaler": "replay", "replay_source": f"s{seed}_r0_threshold",
                                            "groups": ["r1", "replay", f"s{seed}"]}
    strategies["hll_static"] = {"router": "least_loaded", "scaler": "static", "instrument": True,
                                "groups": ["h_ll", "static"]}
    strategies["hll_threshold"] = {"router": "least_loaded", "scaler": "threshold", "instrument": True,
                                   "groups": ["h_ll", "threshold"]}
    return {"name": "x", "checkpoints": {f"routing_s{s}": f"models/candidates/routing_sim_s{s}.zip"
                                         for s in (40, 48, 104)}, "strategies": strategies}


def test_segment_order_follows_the_registration():
    out = segs.build_segments(_holdout_like())
    assert [s["name"] for s in out] == [
        "hll", "s40_static", "s40_threshold", "s40_replay", "s48_static", "s48_threshold", "s48_replay",
        "s104_static", "s104_threshold", "s104_replay"]
    assert out[0]["strategies"] == ["hll_static", "hll_threshold"]
    assert out[1]["strategies"] == ["s40_r0_static", "s40_r1_static"]
    assert out[3]["strategies"] == ["s40_r1_replay"]
    names = [n for s in out for n in s["strategies"]]
    assert sorted(names) == sorted(_holdout_like()["strategies"])  # every strategy exactly once


def test_segment_seed_falls_back_to_the_checkpoint_path():
    raw = {"checkpoints": {"routing": "models/candidates/routing_sim_s13.zip"},
           "strategies": {"r1_threshold": {"router": "ppo_rank", "scaler": "threshold"},
                          "r1_static": {"router": "ppo_rank", "scaler": "static"},
                          "plain": {"router": "ppo", "routing_checkpoint": "v1", "scaler": "static"}}}
    raw["checkpoints"]["v1"] = "models/ppo_v2.zip"
    assert [(s["name"], s["strategies"]) for s in segs.build_segments(raw)] == [
        ("s13_static", ["r1_static"]), ("s13_threshold", ["r1_threshold"]), ("other_static", ["plain"])]


@pytest.mark.parametrize("name", ["holdout", "dev", "exploratory", "selfreplay", "retroactive"])
def test_follow_up_configs_segment_every_strategy_once(name):
    raw = yaml.safe_load((ROOT / "configs" / "experiments" / f"fallback_followup_{name}.yaml").read_text())
    out = segs.build_segments(raw)
    names = [n for s in out for n in s["strategies"]]
    assert sorted(names) == sorted(raw["strategies"])
    seeds = [s["checkpoint_seed"] for s in out if s["checkpoint_seed"] is not None]
    assert seeds == sorted(seeds) and not any(s["name"].startswith("other") for s in out)
    for s in out:  # a replay segment always follows the segment of its source
        for n in s["strategies"]:
            src = raw["strategies"][n].get("replay_source")
            if src:
                assert next(i for i, t in enumerate(out) if src in t["strategies"]) < out.index(s)


def test_other_process_detection_ignores_self_ancestors_and_shell_wrappers():
    procs = [
        {"pid": 1, "ppid": 0, "cmd": "explorer.exe"},
        {"pid": 10, "ppid": 1, "cmd": '"C:/Program Files/Git/bin/bash.exe" -c "python -m evaluation run --config x"'},
        {"pid": 11, "ppid": 10, "cmd": "C:\\repo\\.venv\\Scripts\\python.exe scripts/run_followup_segments.py --config x"},
        {"pid": 20, "ppid": 1, "cmd": '"C:\\Python311\\python.exe" -m rl.train_sim --kind routing --seed 48'},
        {"pid": 21, "ppid": 1, "cmd": "python -m evaluation run --config y"},
        {"pid": 22, "ppid": 1, "cmd": "python -m pytest -q"},
    ]
    assert [p["pid"] for p in segs.other_processes(procs, own_pid=11)] == [20, 21]
