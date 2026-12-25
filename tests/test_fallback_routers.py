"""Fallback-ranking follow-up (G0): routers R0-R3, topology snapshots, action replay, sidecars,
scenario filters, replay resolution on resume, run-start manifest and unchanged episode keys."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

import evaluation.runner as runner
from evaluation.metrics import compute_episode_metrics
from evaluation.runner import episode_key, load_experiment, plan_experiment, read_records, run_experiment
from rl.cluster_sim import ClusterSimulator
from rl.episode_instrumentation import (
    N_SNAPSHOT_COLUMNS,
    RecordingScaler,
    ReplayScaler,
    action_sequence_sha256,
    build_episode_instrumentation,
    load_sidecar,
    topology_snapshot,
)
from rl.fallback_routers import R3_PRIORITY_INDEX, FallbackPPORouter, stable_softmax
from rl.policies import NumpyMlpPolicy, make_scaler
from rl.scenarios import generate_trace, load_scenario
from rl.sim_env import PPORouterV2

ROOT = Path(__file__).resolve().parent.parent
S13 = ROOT / "models" / "candidates" / "routing_sim_s13.zip"
RULES = ("simulator", "rank", "least_loaded", "fixed")
WF = {"duration_s": 360, "warmup_s": 20}  # covers the GPU correlated crash at 300 s: ineligible picks occur


@pytest.fixture(scope="module")
def s13():
    return NumpyMlpPolicy.from_sb3(S13)


def _nan_equal(a, b) -> bool:
    """Exact equality where NaN equals NaN (and only NaN); no tolerance."""
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys() and all(
            _nan_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_nan_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.shape == b.shape and a.dtype == b.dtype and bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return bool(a == b) and type(a) is type(b)


def _assert_identical(res_a, res_b, cfg):
    for f in ("arrival_s", "model_idx", "status", "pool", "start_s", "finish_s", "cold"):
        assert _nan_equal(getattr(res_a, f), getattr(res_b, f)), f
    assert res_a.timeseries.keys() == res_b.timeseries.keys()
    for k in res_a.timeseries:
        assert _nan_equal(res_a.timeseries[k], res_b.timeseries[k]), k
    assert _nan_equal(res_a.events, res_b.events) and _nan_equal(res_a.workers, res_b.workers)
    assert _nan_equal(res_a.counters, res_b.counters)
    assert _nan_equal(res_a.cost, res_b.cost) and _nan_equal(res_a.cost_by_pool, res_b.cost_by_pool)
    m_a, m_b = compute_episode_metrics(res_a, cfg), compute_episode_metrics(res_b, cfg)
    assert m_a.keys() == m_b.keys()
    for k in m_a:
        assert _nan_equal(m_a[k], m_b[k]), k


def _episode(router, scaler, scen="worker_failures", overrides=None, seed=0):
    cfg = load_scenario(scen, overrides if overrides is not None else WF)
    res = ClusterSimulator(generate_trace(cfg, seed), router, scaler).run()
    return cfg, res


# ------------------------------------------------------------------------- rules on a fake simulator
class FakePolicy:
    obs_dim = 20
    action_nvec = [3]

    def __init__(self, z):
        self.z = np.asarray(z, dtype=np.float64)

    def logits(self, obs):
        return self.z.copy()


class FakeSim:
    req_model = np.zeros(10, dtype=np.int64)

    def __init__(self, elig, queues=(5, 1, 3), busy=(1, 2, 0)):
        self.elig, self.queues, self.busy = list(elig), queues, busy

    def eligible_pools(self, now):
        return list(self.elig)

    def pool_load(self, p, now):
        return self.busy[p], 4

    def queue_len(self, p):
        return self.queues[p]

    def pool_warm(self, p, m, now):
        return False


@pytest.fixture
def fake_obs(monkeypatch):
    import rl.sim_env

    monkeypatch.setattr(rl.sim_env, "routing_obs_v2", lambda sim, req, now: np.zeros(20, dtype=np.float32))


def test_eligible_original_pick_is_never_changed_and_fallbacks_follow_their_rule(fake_obs):
    from routing.policy_core import PoolSnapshot, least_loaded_choice

    rng = np.random.default_rng(0)
    masks = [[0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2]]
    for _ in range(200):
        z = rng.normal(0, 2, size=3)
        orig = int(np.argmax(z))
        for elig in masks:
            sim = FakeSim(elig)
            for rule in RULES:
                router = FallbackPPORouter(FakePolicy(z), rule)
                router.reset(np.random.default_rng(0))
                pick = router.choose(sim, 0, 1.0)
                if orig in elig or rule == "simulator":
                    assert pick == orig, (rule, z, elig)
                    continue
                assert pick in elig
                if rule == "rank":
                    assert pick == max(elig, key=lambda p: z[p])
                elif rule == "fixed":
                    assert pick == next(p for p in R3_PRIORITY_INDEX if p in elig)
                else:
                    snaps = [PoolSnapshot(index=p, queue_depth=sim.queues[p], busy=sim.busy[p], slots=4) for p in elig]
                    assert pick == least_loaded_choice(snaps)


def test_r3_priority_order_is_gpu_quantized_cpu():
    from rl.scenarios import POOLS

    assert [POOLS[i] for i in R3_PRIORITY_INDEX] == ["gpu", "quantized", "cpu"]


def test_deterministic_rules_draw_no_random_numbers(fake_obs):
    for rule in ("rank", "least_loaded", "fixed"):
        rng = np.random.default_rng(5)
        state = rng.bit_generator.state
        router = FallbackPPORouter(FakePolicy([0.0, 3.0, 1.0]), rule)
        router.reset(rng)
        assert router.choose(FakeSim([0, 2]), 0, 1.0) in (0, 2)
        assert rng.bit_generator.state == state


def test_near_tie_logits_route_by_logits_and_count_a_rank_discrepancy(fake_obs):
    z = np.array([0.0, np.nextafter(0.0, 1.0), -1.0])
    p = stable_softmax(z)
    assert int(np.argmax(z)) == 1 and int(np.argmax(p)) == 0  # precondition: the two argmaxes disagree
    for rule in RULES:
        router = FallbackPPORouter(FakePolicy(z), rule)
        router.reset(np.random.default_rng(0))
        assert router.choose(FakeSim([0, 1, 2]), 0, 1.0) == 1
        assert router._smax == [0] and router._orig == [1]
        assert router._logit_req == [0]  # the unusual decision keeps its logits
    # the ineligible case: argmax over eligible logits, never softmax
    router = FallbackPPORouter(FakePolicy([np.nextafter(0.0, 1.0), 0.0, 5.0]), "rank")
    router.reset(np.random.default_rng(0))
    assert router.choose(FakeSim([0, 1]), 0, 1.0) == 0


def test_router_rejects_non_v2_checkpoints():
    class V1:
        obs_dim = 14
        action_nvec = [3]

    with pytest.raises(ValueError):
        FallbackPPORouter(V1(), "rank")
    with pytest.raises(ValueError):
        FallbackPPORouter(FakePolicy([0, 0, 0]), "softmax")


# ------------------------------------------------------------------------- real episodes
def test_r0_is_bit_identical_to_the_existing_ppo_router(s13):
    cfg, res_a = _episode(PPORouterV2(s13), make_scaler("threshold"))
    r0 = FallbackPPORouter(s13, "simulator")
    _, res_b = _episode(r0, make_scaler("threshold"))
    _assert_identical(res_a, res_b, cfg)
    log, _ = r0.episode_log(res_b)
    assert log["n_orig_ineligible"] > 0 and log["n_random_fallback"] == log["n_orig_ineligible"] == log["n_override"]
    assert log["fallback_ineligible"] + log["fallback_empty"] == res_b.counters["router_fallbacks"]


@pytest.mark.parametrize("rule", ["rank", "least_loaded", "fixed"])
def test_r1_r2_r3_equal_r0_when_every_pool_is_always_eligible(s13, rule):
    over = {"duration_s": 200, "warmup_s": 20}
    r0 = FallbackPPORouter(s13, "simulator")
    cfg, res_a = _episode(r0, make_scaler("threshold"), scen="normal_nonstationary", overrides=over)
    router = FallbackPPORouter(s13, rule)
    _, res_b = _episode(router, make_scaler("threshold"), scen="normal_nonstationary", overrides=over)
    _assert_identical(res_a, res_b, cfg)
    la, _ = r0.episode_log(res_a)
    lb, _ = router.episode_log(res_b)
    assert la["min_eligible_pool_count"] == 3 and la["n_orig_ineligible"] == 0
    assert la["decision_sha256"] == lb["decision_sha256"]


@pytest.mark.parametrize("rule", ["rank", "least_loaded", "fixed"])
def test_deterministic_fallbacks_never_trigger_the_simulator_fallback(s13, rule):
    router = FallbackPPORouter(s13, rule)
    _, res = _episode(router, make_scaler("static"))
    log, arrays = router.episode_log(res)
    assert log["n_orig_ineligible"] > 0 and log["n_override"] == log["n_orig_ineligible"]
    assert log["n_random_fallback"] == 0 and res.counters["router_fallbacks"] == log["fallback_empty"] == 0
    assert abs(sum(log["final_pool_shares_among_overrides"].values()) - 1) < 1e-12
    assert len(arrays["logit_req"]) >= log["n_orig_ineligible"]
    assert np.all(arrays["logit_fallback_draw_index"] == -1)


def test_fallback_split_sums_to_router_fallbacks_with_empty_eligible_sets(s13):
    """All three pools crash at 100 s: requests arrive with no eligible pool (router not called)."""
    ev = [{"type": "correlated_crash", "at_s": 100, "pool": p, "fraction": 1.0} for p in ("cpu", "gpu", "quantized")]
    over = {"duration_s": 200, "warmup_s": 20, "failures": {"events": ev, "random_crash_rate_per_worker_hour": 0.0}}
    for rule in RULES:
        router = FallbackPPORouter(s13, rule)
        _, res = _episode(router, RecordingScaler(make_scaler("threshold")), overrides=over)
        log, arrays = router.episode_log(res)
        assert log["fallback_empty"] > 0 and log["n_empty_eligible"] == log["fallback_empty"]
        assert log["fallback_ineligible"] + log["fallback_empty"] == res.counters["router_fallbacks"]
        assert log["min_eligible_pool_count"] == 0
        assert log["n_decisions"] + log["fallback_empty"] == log["n_requests_routed"]
        if rule == "simulator":
            drawn = arrays["logit_fallback_draw_index"]
            assert (drawn >= 0).sum() == log["n_random_fallback"] > 0


def test_full_dump_keeps_every_logit_row(s13):
    router = FallbackPPORouter(s13, "rank", full_dump=True)
    _, res = _episode(router, make_scaler("static"), overrides={"duration_s": 120, "warmup_s": 20})
    log, arrays = router.episode_log(res)
    assert arrays["logit_logits"].shape == (log["n_decisions"], 3)
    assert np.array_equal(arrays["logit_req"], arrays["decision_req"])


def test_recording_scaler_is_transparent_and_snapshots_every_decision_tick(s13):
    cfg, res_a = _episode(FallbackPPORouter(s13, "simulator"), make_scaler("threshold"))
    rec = RecordingScaler(make_scaler("threshold"))
    router = FallbackPPORouter(s13, "simulator")
    _, res_b = _episode(router, rec)
    _assert_identical(res_a, res_b, cfg)
    info, arrays = build_episode_instrumentation(res_b, router, rec, 1, WF["duration_s"])
    assert info["n_snapshots"] == WF["duration_s"] == len(arrays["actions"])
    assert info["snapshot_ticks_complete"]
    assert arrays["snapshots"].shape == (WF["duration_s"], N_SNAPSHOT_COLUMNS) and arrays["snapshots"].dtype == np.int16
    assert arrays["snapshot_identity"].dtype == np.uint64
    # realized spawns / terminations per tick add up to the simulator's counters
    assert arrays["realized"][:, 0].sum() == res_b.counters["spawns"]
    assert arrays["realized"][:, 1].sum() == res_b.counters["terminations"]
    assert arrays["realized"][:, 2].sum() == res_b.counters["spawns_blocked"]
    # the eligible mask column agrees with the simulator's per-tick eligible-pool count where it is
    # measured at the same time (t = 0: nothing has changed between the snapshot and accounting)
    assert int(arrays["snapshots"][0, -1]) == 7


def test_topology_snapshot_is_read_only(s13):
    cfg = load_scenario("worker_failures", WF)
    sim = ClusterSimulator(generate_trace(cfg, 0), FallbackPPORouter(s13, "simulator"), make_scaler("threshold"))
    for t in range(310):
        sim.step_tick(t)
    before = [(w.wid, w.state, w.last_hb, w.stalled_until) for w in sim.workers]
    snap, ident = topology_snapshot(sim, 310.0)
    snap2, ident2 = topology_snapshot(sim, 310.0)
    assert np.array_equal(snap, snap2) and ident == ident2
    assert before == [(w.wid, w.state, w.last_hb, w.stalled_until) for w in sim.workers]
    assert snap.shape == (N_SNAPSHOT_COLUMNS,)


def test_r0_self_replay_is_bit_identical_to_natural_threshold(s13):
    rec_a = RecordingScaler(make_scaler("threshold"))
    ra = FallbackPPORouter(s13, "simulator")
    cfg, res_a = _episode(ra, rec_a)
    info_a, arr_a = build_episode_instrumentation(res_a, ra, rec_a, 1, WF["duration_s"])
    assert info_a["realized_totals"]["spawns"] > 0  # the scaler actually acted
    src = {"source_key": "k", "action_sha256": info_a["action_sequence_sha256"], **arr_a}
    rec_b = RecordingScaler(ReplayScaler(arr_a["action_ticks"], arr_a["actions"]))
    rb = FallbackPPORouter(s13, "simulator")
    _, res_b = _episode(rb, rec_b)
    _assert_identical(res_a, res_b, cfg)
    info_b, arr_b = build_episode_instrumentation(res_b, rb, rec_b, 1, WF["duration_s"], src)
    assert info_b["decision_sha256"] == info_a["decision_sha256"]
    assert info_b["action_sequence_sha256"] == info_a["action_sequence_sha256"]
    rep = info_b["replay"]
    assert rep["actions_match_source"] and rep["no_divergence"] and rep["first_divergence_tick"] is None
    assert rep["topology_agreement_whole_episode"] == rep["topology_agreement_post_divergence"] == 100.0
    assert rep["identity_agreement_whole_episode"] == 100.0 and rep["n_missing_snapshots"] == 0
    assert rep["action_realization_agreement"] == 100.0 and rep["replay_only_empty_pool_ticks"] == []


def test_r1_replay_reports_divergence(s13):
    rec_a = RecordingScaler(make_scaler("threshold"))
    ra = FallbackPPORouter(s13, "simulator")
    _, res_a = _episode(ra, rec_a)
    info_a, arr_a = build_episode_instrumentation(res_a, ra, rec_a, 1, WF["duration_s"])
    src = {"source_key": "k", "action_sha256": info_a["action_sequence_sha256"], **arr_a}
    rec_b = RecordingScaler(ReplayScaler(arr_a["action_ticks"], arr_a["actions"]))
    rb = FallbackPPORouter(s13, "rank")
    _, res_b = _episode(rb, rec_b)
    info_b, _ = build_episode_instrumentation(res_b, rb, rec_b, 1, WF["duration_s"], src)
    rep = info_b["replay"]
    assert rep["actions_match_source"] and not rep["no_divergence"]
    r = rep["first_divergence_request"]
    assert rep["first_divergence_tick"] == int(np.ceil(res_b.arrival_s[r]))
    assert 0.0 <= rep["topology_agreement_post_divergence"] <= 100.0


def test_replay_scaler_refuses_unknown_ticks():
    rs = ReplayScaler(np.array([0, 1]), np.array([[1, 1, 1], [2, 1, 0]]))
    assert rs.decide(None, 1.0) == [2, 1, 0]
    with pytest.raises(ValueError, match="tick 2"):
        rs.decide(None, 2.0)


def test_action_sequence_hash_is_canonical():
    t = np.arange(3)
    a = np.array([[1, 1, 1], [2, 1, 0], [1, 0, 1]])
    assert action_sequence_sha256(t, a) == action_sequence_sha256(t.astype(np.int32), a.astype(np.int8))
    assert action_sequence_sha256(t, a) != action_sequence_sha256(t, a[::-1])


# ------------------------------------------------------------------------- runner integration
def _cfg(tmp_path, strategies, name="g0unit", seeds=1, scenarios=("reference_lifecycle", "worker_failures")):
    cfg = {
        "name": name,
        "registration_sha256": "unit-test",  # unknown top-level keys are tolerated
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


BASE_STRATEGIES = {
    "ll_static": {"router": "least_loaded", "scaler": "static"},
    "r0_threshold": {"router": "ppo_r0", "scaler": "threshold", "scenarios": ["worker_failures"],
                     "full_dump_seeds": [0]},
    "r1_replay": {"router": "ppo_rank", "scaler": "replay", "replay_source": "r0_threshold",
                  "scenarios": ["worker_failures"]},
    "r0_self_replay": {"router": "ppo_r0", "scaler": "replay", "replay_source": "r0_threshold",
                       "scenarios": ["worker_failures"]},
}


@pytest.fixture(scope="module")
def g0_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("g0")
    cfg = _cfg(tmp, BASE_STRATEGIES)
    res = run_experiment(cfg, results_root=tmp / "results", log=lambda *_: None)
    return tmp, cfg, res


def test_scenario_filter_limits_keys_and_records(g0_run):
    tmp, cfg, res = g0_run
    plan = plan_experiment(load_experiment(cfg))
    assert len(plan["keys"]) == 5  # ll_static in both scenarios, three worker_failures-only strategies
    assert not any(k[0] == "reference_lifecycle" and k[2] != "ll_static" for k in plan["keys"])
    recs = read_records(res["episodes_path"])
    assert res["ok"] == 5 and res["errors"] == 0 and res["complete"] and len(recs) == 5
    assert {(r["scenario"], r["strategy"]) for r in recs} == {(s, n) for s, _, n in plan["keys"]}


def test_instrumented_records_have_verified_sidecars_and_plain_records_do_not(g0_run):
    tmp, cfg, res = g0_run
    by = {(r["scenario"], r["strategy"]): r for r in read_records(res["episodes_path"])}
    for (_scen, sname), r in by.items():
        if sname == "ll_static":
            assert not {"sidecar", "instrumentation", "replay_source_key"} & set(r)
            continue
        arrays = load_sidecar(r["sidecar"], runner.REPO_ROOT)
        info = r["instrumentation"]
        assert info["n_snapshots"] == WF["duration_s"] and info["snapshot_ticks_complete"]
        assert action_sequence_sha256(arrays["action_ticks"], arrays["actions"]) == info["action_sequence_sha256"]
        assert info["fallback_ineligible"] + info["fallback_empty"] == r["counters"]["router_fallbacks"]
        assert len(arrays["final_pool"]) == r["n_requests"]
    src = by[("worker_failures", "r0_threshold")]
    assert src["instrumentation"]["full_dump"] and src["instrumentation"]["n_logit_rows"] == \
        src["instrumentation"]["n_decisions"]
    for name in ("r1_replay", "r0_self_replay"):
        rep = by[("worker_failures", name)]
        assert rep["replay_source_key"] == src["episode_key"]
        assert rep["replay_source_action_sha256"] == src["instrumentation"]["action_sequence_sha256"]
        assert rep["instrumentation"]["replay"]["actions_match_source"]
    self_rep = by[("worker_failures", "r0_self_replay")]
    assert _nan_equal(self_rep["metrics"], src["metrics"])
    assert self_rep["instrumentation"]["decision_sha256"] == src["instrumentation"]["decision_sha256"]


def test_run_manifest_marks_run_complete(g0_run):
    _, _, res = g0_run
    manifest = json.loads(res["manifest_path"].read_text())
    assert manifest["runs"][-1]["status"] == "complete" and manifest["complete"]
    assert "fallback_code_hash" in manifest["runs"][-1]["provenance"]
    assert manifest["experiment_config"]["registration_sha256"] == "unit-test"


def test_replay_resolves_a_cached_source_from_its_sidecar(g0_run):
    """A changed replay strategy reruns alone; its source comes from the cached record's sidecar."""
    tmp, _, res = g0_run
    strategies = json.loads(json.dumps(BASE_STRATEGIES))
    strategies["r1_replay"]["groups"] = ["changed"]  # new key for this strategy only
    cfg = _cfg(tmp, strategies)
    res2 = run_experiment(cfg, results_root=tmp / "results", log=lambda *_: None)
    assert res2["ok"] == 1 and res2["reused"] == 4 and res2["errors"] == 0
    recs = read_records(res["episodes_path"])
    src = next(r for r in recs if r["strategy"] == "r0_threshold")
    new = recs[-1]
    assert new["strategy"] == "r1_replay" and new["status"] == "ok"
    assert new["replay_source_key"] == src["episode_key"]
    first = next(r for r in recs if r["strategy"] == "r1_replay")
    assert _nan_equal(first["metrics"], new["metrics"])  # in-process and cached source give the same episode


def test_replay_with_a_corrupt_cached_source_is_an_error(g0_run):
    tmp, _, res = g0_run
    src = next(r for r in read_records(res["episodes_path"]) if r["strategy"] == "r0_threshold")
    path = Path(src["sidecar"]["path"])
    path = path if path.is_absolute() else runner.REPO_ROOT / path
    path.write_bytes(path.read_bytes() + b"tampered")
    strategies = json.loads(json.dumps(BASE_STRATEGIES))
    strategies["r1_replay"]["groups"] = ["changed-again"]
    cfg = _cfg(tmp, strategies)
    res3 = run_experiment(cfg, results_root=tmp / "results", log=lambda *_: None)
    assert res3["errors"] == 1 and not res3["complete"]
    bad = read_records(res["episodes_path"])[-1]
    assert bad["status"] == "error" and "sha256 mismatch" in bad["error"] and "r0_threshold" in bad["error"]
    manifest = json.loads(res3["manifest_path"].read_text())
    assert manifest["runs"][-1]["status"] == "incomplete"


def test_replay_of_a_failed_source_is_an_error(tmp_path, monkeypatch):
    import rl.fallback_routers as fr

    real = fr.FallbackPPORouter.episode_log

    def broken(self, res):
        if self.rule == "simulator":
            raise RuntimeError("boom")
        return real(self, res)

    monkeypatch.setattr(fr.FallbackPPORouter, "episode_log", broken)
    cfg = _cfg(tmp_path, {k: BASE_STRATEGIES[k] for k in ("r0_threshold", "r1_replay")},
               scenarios=("worker_failures",))
    res = run_experiment(cfg, results_root=tmp_path / "results", log=lambda *_: None)
    recs = {r["strategy"]: r for r in read_records(res["episodes_path"])}
    assert recs["r0_threshold"]["status"] == "error" and "metrics" not in recs["r0_threshold"]
    assert recs["r1_replay"]["status"] == "error"
    assert "replay source r0_threshold failed" in recs["r1_replay"]["error"]


def test_interrupted_run_leaves_a_manifest_naming_the_run(tmp_path, monkeypatch):
    def interrupted(payload):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "_run_task", interrupted)
    cfg = _cfg(tmp_path, {"ll_static": {"router": "least_loaded", "scaler": "static"}},
               scenarios=("reference_lifecycle",))
    with pytest.raises(KeyboardInterrupt):
        run_experiment(cfg, results_root=tmp_path / "results", log=lambda *_: None)
    manifest = json.loads((tmp_path / "results" / "raw" / "g0unit" / "manifest.json").read_text())
    run = manifest["runs"][-1]
    assert run["status"] == "started" and run["run_id"] and run["started_utc"]
    assert run["provenance"]["git_head"] and "finished_utc" not in run
    assert manifest["expected_episodes"] == 1 and not manifest["complete"]


@pytest.mark.parametrize("bad, match", [
    ({"router": "ppo_rank", "scaler": "replay", "replay_source": "nope"}, "not a strategy"),
    ({"router": "ppo_rank", "scaler": "replay", "replay_source": "ll"}, "must be router ppo_r0"),
    ({"router": "ppo_rank", "scaler": "replay", "replay_source": "r0s"}, "must be router ppo_r0"),
    ({"router": "ppo", "scaler": "replay", "replay_source": "r0t"}, "action replay needs"),
    ({"router": "ppo_rank", "scaler": "replay", "replay_source": "r0t", "routing_checkpoint": "other"},
     "same routing checkpoint"),
    ({"router": "ppo_rank", "scaler": "replay", "replay_source": "r0wf"}, "does not run in every scenario"),
    ({"router": "ppo_rank", "scaler": "static", "scenarios": ["traffic_burst"]}, "non-empty list"),
    ({"router": "least_loaded", "scaler": "static", "full_dump_seeds": [0]}, "instrumented"),
])
def test_invalid_followup_strategies_are_rejected(tmp_path, bad, match):
    strategies = {"ll": {"router": "least_loaded", "scaler": "threshold"},
                  "r0s": {"router": "ppo_r0", "scaler": "static"},
                  "r0t": {"router": "ppo_r0", "scaler": "threshold"},
                  "r0wf": {"router": "ppo_r0", "scaler": "threshold", "scenarios": ["worker_failures"]},
                  "bad": bad}
    with pytest.raises(ValueError, match=match):
        load_experiment(_cfg(tmp_path, strategies))


# ------------------------------------------------------------------------- episode keys
def test_existing_episode_keys_are_unchanged():
    """Literal keys computed with evaluation/runner.py at commit 0ad5a23 (before the follow-up code)."""
    h = {"routing": "abc", "routing_v1": "def"}
    expected = [
        ({"router": "ppo", "scaler": "threshold"},
         "32501d7a0aef7d663cc0483ccc7a422fe5add59c0251267bdec420422616f868"),
        ({"router": "ppo_masked", "scaler": "static"},
         "1176fe3a8a46acaa7e9546a1ad27fabb32533d728e71c8b96e5c64bf83e122e7"),
        ({"router": "least_loaded", "scaler": "threshold", "groups": ["x"]},
         "0dec0376b0df29fe5953fd1eded962d7264e9d045ffcb6d37f3fe48bfa945bba"),
        ({"router": "ppo", "routing_checkpoint": "routing_v1", "scaler": "static"},
         "9ce8e67192e46e04f6a38cacad2bce423994e8c16302b9ee25d63c3017f0b54c"),
    ]
    for spec, key in expected:
        assert episode_key("fp", "sh", 7000, "s", spec, h) == key, spec


def test_frozen_holdout_regression_keys_are_unchanged():
    """The G0 regression tasks (holdout config, seeds 7000-7001) keep the keys of the frozen records."""
    import hashlib

    plan = plan_experiment(load_experiment(ROOT / "configs" / "experiments" / "masked_routing_holdout.yaml"))
    keys = [plan["keys"][k] for k in sorted(plan["keys"]) if k[1] in (7000, 7001)]
    assert len(keys) == 64
    assert hashlib.sha256("".join(keys).encode()).hexdigest() == \
        "2eaa8fbac0748b41c463df1d26193ddd3789d5f9f6b7f73fcc6886ab2a6b2f3c"


def test_followup_keys_track_the_new_code_and_the_replay_source(monkeypatch):
    h = {"routing": "abc"}
    plain = {"router": "ppo", "scaler": "threshold"}
    r1 = {"router": "ppo_rank", "scaler": "static"}
    rep = {"router": "ppo_rank", "scaler": "replay", "replay_source": "src"}
    k_plain = episode_key("fp", "sh", 1, "s", plain, h)
    k_r1 = episode_key("fp", "sh", 1, "s", r1, h)
    k_rep = episode_key("fp", "sh", 1, "s", rep, h, replay_source_key="A")
    assert k_rep != episode_key("fp", "sh", 1, "s", rep, h, replay_source_key="B")
    with pytest.raises(ValueError):
        episode_key("fp", "sh", 1, "s", rep, h)
    monkeypatch.setattr(runner, "fallback_code_hash", lambda: "changed")
    assert episode_key("fp", "sh", 1, "s", plain, h) == k_plain
    assert episode_key("fp", "sh", 1, "s", r1, h) != k_r1
    assert episode_key("fp", "sh", 1, "s", rep, h, replay_source_key="A") != k_rep


# ------------------------------------------------------------------------- generated configs
def test_config_generator_matches_registered_episode_counts():
    spec = importlib.util.spec_from_file_location("make_followup_configs", ROOT / "scripts" / "make_followup_configs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    configs = mod.build_configs()
    counts = {name: mod.count_episodes(cfg) for name, cfg in configs.items()}
    assert counts["fallback_followup_dev"]["total"] == 400
    assert counts["fallback_followup_holdout"]["total"] == 5600
    assert counts["fallback_followup_exploratory"]["total"] == 1020
    assert counts["fallback_followup_retroactive"]["total"] == 160
    assert counts["fallback_followup_selfreplay"]["replay"] == 320
    assert counts["fallback_followup_holdout"]["full_dump"] == 16 * 11
    assert counts["fallback_followup_exploratory"]["full_dump"] == 3 * 11
