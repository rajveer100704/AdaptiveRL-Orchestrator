import json

import numpy as np

from evaluation import followup_analysis as fa

ARMS = {"R0": "ppo_r0", "R1": "ppo_rank", "R2": "ppo_ll", "R3": "ppo_fixed"}


def _rec(i, ckpt, arm, scaler, seed, success, p99, extra=None):
    rp = {"topology_agreement_post_divergence": 95.0, "topology_agreement_whole_episode": 97.0,
          "identity_agreement_whole_episode": 90.0, "no_divergence": False, "n_missing_snapshots": 0,
          "replay_only_empty_pool_ticks": [], "first_divergence_tick": 100}
    ins = {"arm": arm, "n_decisions": 1000, "n_orig_ineligible": 10, "router_fallbacks": 10}
    if scaler == "replay":
        ins["replay"] = rp
    m = {"success_rate": success, "latency_p99_s": p99, "latency_p95_s": p99 * 0.8, "latency_p50_s": p99 * 0.3,
         "timeout_rate": 1 - success, "queue_backlog_mean": 1.0, "cost_total": 10.0,
         "cost_per_successful_request": 0.01, "quality_degradation_mean": 0.01, "scaling_oscillations": 2.0}
    m.update(extra or {})
    return {"episode_key": f"k{i}", "status": "ok", "strategy": f"{ckpt}_{arm}_{scaler}", "scaler": scaler,
            "scenario": "worker_failures", "seeds": {"evaluation_seed": seed}, "n_requests": 1000,
            "strategy_spec": {"routing_checkpoint": ckpt, "router": ARMS[arm]}, "instrumentation": ins, "metrics": m}


def _write(tmp_path, r1_gain):
    rng = np.random.default_rng(0)
    recs, i = [], 0
    cells = [("R0", "static"), ("R1", "static"), ("R2", "static"), ("R3", "static"),
             ("R0", "threshold"), ("R1", "threshold"), ("R2", "threshold"), ("R3", "threshold"),
             ("R1", "replay"), ("R2", "replay"), ("R3", "replay")]
    for k in range(16):
        ckpt = f"routing_s{40 + 8 * k}"
        for s in range(9000, 9020):
            base = 0.90 + rng.normal(0, 0.005)
            p99 = 3.0 + rng.normal(0, 0.1)
            for arm, cap in cells:
                gain = r1_gain if arm == "R1" else 0.0
                recs.append(_rec(i, ckpt, arm, cap, s, base + gain + rng.normal(0, 0.001), p99 * (1 - 5 * gain)))
                i += 1
    p = tmp_path / "episodes.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    return p


def test_clear_effect_is_accepted(tmp_path):
    res = fa.run_analysis(_write(tmp_path, 0.02), 16, "confirmatory", n_boot=200)
    assert res["valid"], res["problems"]
    assert all(res["tests"][t]["passed"] for t in fa.TESTS)
    assert all(a["verdict"] == "accepted" for a in res["acceptance"].values())
    assert res["topology"]["R1"]["passed"]
    assert res["interpretation"]["policy_ranking_adds_value"]
    assert not res["interpretation"]["non_inferiority_not_established"]
    md = fa.render_markdown(res)
    assert "| H1s | **accepted** | none |" in md


def test_no_effect_is_not_accepted(tmp_path):
    res = fa.run_analysis(_write(tmp_path, 0.0), 16, "confirmatory", n_boot=200)
    assert not res["tests"]["H1s.success_sup"]["passed"]
    assert res["acceptance"]["H2"]["verdict"] == "not accepted"
    assert res["acceptance"]["H1s"]["verdict"] in ("not accepted", "inconclusive")
    # identical arms are non-inferior on p99 (rho = 0 < +0.10)
    assert res["tests"]["H3.p99_ni"]["passed"]
    assert res["interpretation"]["non_inferiority_not_established"] == (res["acceptance"]["H3"]["verdict"] != "accepted")


def test_r1_worse_than_r2_flags_non_inferiority_not_established(tmp_path):
    res = fa.run_analysis(_write(tmp_path, -0.02), 16, "confirmatory", n_boot=200)
    assert res["acceptance"]["H3"]["verdict"] == "not accepted"
    assert res["interpretation"]["non_inferiority_not_established"]
    assert not res["interpretation"]["non_inferiority_to_load_aware_baseline"]


def test_missing_checkpoint_invalidates(tmp_path):
    p = _write(tmp_path, 0.02)
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if '"routing_s160"' not in ln]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    res = fa.run_analysis(p, 16, "confirmatory", n_boot=50)
    assert not res["valid"]
    assert any("expected 16 checkpoints" in x for x in res["problems"])
