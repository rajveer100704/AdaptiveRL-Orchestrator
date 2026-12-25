"""Registered analysis of the fallback-ranking follow-up (registration version 1.0).

Reads the episode records of one follow-up experiment and produces, without any free choice:

* the ten confirmatory one-sided tests (``confirmatory_family``), Holm-adjusted, with the
  hierarchical-bootstrap bounds and the registered pass rule;
* the acceptance verdict of H1s, H1t, H2, H3 and H4 (``acceptance``), including the D3 point
  criterion, the checkpoint-consistency rule and the harm guards (``margins.harm``);
* the D2 topology manipulation check (median post-divergence agreement over the R1 action-replay
  episodes >= 90 %);
* secondary contrasts (Holm within each metric), the p99 log-ratio sensitivity analysis and the
  conditional fallback analysis (both exploratory), and per-checkpoint diagnostics.

Usage::

    python -m evaluation.followup_analysis --records <episodes.jsonl> --out <dir> [--expected-k 16]
        [--label confirmatory|exploratory|development]

With ``--label exploratory`` or ``development`` every result is reported as exploratory; only the
holdout run on the 16 confirmatory checkpoints is confirmatory.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from evaluation import followup_stats as fs

FAMILY = "worker_failures"
SEED_COUNT = 20

# contrast -> (arm A, arm B, capacity design of A, capacity design of B)
CONTRASTS: dict[str, tuple[str, str, str, str]] = {
    "H1s": ("R1", "R0", "static", "static"),
    "H1t": ("R1", "R0", "threshold", "threshold"),
    "H2": ("R1", "R3", "static", "static"),
    "H3": ("R1", "R2", "static", "static"),
    "H4": ("R1", "R0", "replay", "threshold"),  # R1 replaying R0's actions vs its R0 natural source
}

# test id -> (contrast, metric, statistic, direction of H1, boundary c)
TESTS: dict[str, tuple[str, str, fs.Statistic, fs.Direction, float]] = {
    "H1s.success_sup": ("H1s", "success_rate", "delta", "greater", 0.0),
    "H1s.p99_ni": ("H1s", "latency_p99_s", "rho", "less", 0.10),
    "H1t.success_sup": ("H1t", "success_rate", "delta", "greater", 0.0),
    "H1t.p99_ni": ("H1t", "latency_p99_s", "rho", "less", 0.10),
    "H2.success_sup": ("H2", "success_rate", "delta", "greater", 0.0),
    "H2.p99_sup": ("H2", "latency_p99_s", "delta", "less", 0.0),
    "H3.success_ni": ("H3", "success_rate", "delta", "greater", -0.005),
    "H3.p99_ni": ("H3", "latency_p99_s", "rho", "less", 0.10),
    "H4.success_sup": ("H4", "success_rate", "delta", "greater", 0.0),
    "H4.p99_sup": ("H4", "latency_p99_s", "delta", "less", 0.0),
}

# margins.harm: metric -> (margin, relative?)
HARM_MARGINS = {"cost_total": (0.02, True), "latency_p50_s": (0.05, True), "latency_p95_s": (0.10, True),
                "quality_degradation_mean": (0.005, False)}
HARM_SCOPE = {"H1s": ["cost_total", "latency_p50_s", "latency_p95_s", "quality_degradation_mean"],
              "H1t": ["cost_total", "latency_p50_s", "latency_p95_s", "quality_degradation_mean"],
              "H2": ["quality_degradation_mean"], "H3": ["quality_degradation_mean"], "H4": ["quality_degradation_mean"]}
SECONDARY = ["latency_p95_s", "latency_p50_s", "timeout_rate", "queue_backlog_mean", "cost_total",
             "cost_per_successful_request", "quality_degradation_mean", "scaling_oscillations"]
D3_MIN_EFFECT = 0.005
TOPOLOGY_THRESHOLD = 90.0


def capacity_of(rec: dict[str, Any]) -> str:
    return "replay" if rec["scaler"] == "replay" else str(rec["scaler"])


def load_index(path: Path) -> tuple[dict[tuple, dict], list[str]]:
    """Index ok records of instrumented PPO arms by (checkpoint, arm, capacity, scenario, seed)."""
    idx: dict[tuple, dict] = {}
    problems: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ins = r.get("instrumentation") or {}
            if "arm" not in ins:
                continue  # H_LL and non-instrumented strategies
            if r.get("status") != "ok":
                problems.append(f"error record {r['episode_key']} ({r['strategy']})")
                continue
            ckpt = str(r["strategy_spec"]["routing_checkpoint"])
            key = (ckpt, ins["arm"], capacity_of(r), r["scenario"], int(r["seeds"]["evaluation_seed"]))
            if key in idx and idx[key]["episode_key"] != r["episode_key"]:
                problems.append(f"duplicate cell {key}")
            idx[key] = r  # identical key -> identical deterministic record; keep the latest
    return idx, problems


def ckpt_order(name: str) -> int:
    digits = "".join(ch for ch in name if ch.isdigit())
    return int(digits) if digits else 0


def paired_matrix(idx: dict, contrast: str, metric: str, checkpoints: list[str], seeds: list[int]
                  ) -> tuple[np.ndarray, np.ndarray]:
    arm_a, arm_b, cap_a, cap_b = CONTRASTS[contrast]
    a = np.full((len(checkpoints), len(seeds)), np.nan)
    b = np.full_like(a, np.nan)
    for i, c in enumerate(checkpoints):
        for j, s in enumerate(seeds):
            ra = idx.get((c, arm_a, cap_a, FAMILY, s))
            rb = idx.get((c, arm_b, cap_b, FAMILY, s))
            if ra is not None and rb is not None:
                a[i, j] = float(ra["metrics"][metric])
                b[i, j] = float(rb["metrics"][metric])
    return a, b


def generic_matrix(idx: dict, a_cell: tuple[str, str], b_cell: tuple[str, str], metric: str,
                   checkpoints: list[str], seeds: list[int]) -> tuple[np.ndarray, np.ndarray]:
    a = np.full((len(checkpoints), len(seeds)), np.nan)
    b = np.full_like(a, np.nan)
    for i, c in enumerate(checkpoints):
        for j, s in enumerate(seeds):
            ra = idx.get((c, a_cell[0], a_cell[1], FAMILY, s))
            rb = idx.get((c, b_cell[0], b_cell[1], FAMILY, s))
            if ra is not None and rb is not None:
                a[i, j] = float(ra["metrics"][metric])
                b[i, j] = float(rb["metrics"][metric])
    return a, b


def _finite(x: float) -> float | None:
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else float(x)


def topology_check(idx: dict, checkpoints: list[str], seeds: list[int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in ("R1", "R2", "R3"):
        post, whole, ident, nodiv, missing, empty_created, first_tick = [], [], [], 0, 0, 0, []
        n = 0
        for c in checkpoints:
            for s in seeds:
                r = idx.get((c, arm, "replay", FAMILY, s))
                if r is None:
                    continue
                n += 1
                rp = r["instrumentation"].get("replay") or {}
                post.append(float(rp.get("topology_agreement_post_divergence", 0.0)))
                whole.append(float(rp.get("topology_agreement_whole_episode", 0.0)))
                if rp.get("identity_agreement_whole_episode") is not None:
                    ident.append(float(rp["identity_agreement_whole_episode"]))
                nodiv += bool(rp.get("no_divergence"))
                missing += int(rp.get("n_missing_snapshots", 0) > 0)
                empty_created += len(rp.get("replay_only_empty_pool_ticks") or [])
                if rp.get("first_divergence_tick") is not None:
                    first_tick.append(int(rp["first_divergence_tick"]))
        if not n:
            continue
        entry: dict[str, Any] = {
            "episodes": n,
            "median_post_divergence_agreement": float(np.median(post)),
            "median_whole_episode_agreement": float(np.median(whole)),
            "share_below_90_post_divergence": float(np.mean(np.asarray(post) < 90.0)),
            "share_below_90_whole_episode": float(np.mean(np.asarray(whole) < 90.0)),
            "median_identity_agreement": float(np.median(ident)) if ident else None,
            "no_divergence_pairs": nodiv,
            "episodes_with_missing_snapshots": missing,
            "replay_created_empty_pool_ticks": empty_created,
            "median_first_divergence_tick": float(np.median(first_tick)) if first_tick else None,
        }
        if arm == "R1":
            entry["primary_threshold"] = TOPOLOGY_THRESHOLD
            entry["passed"] = bool(float(np.median(post)) >= TOPOLOGY_THRESHOLD and missing == 0)
        out[arm] = entry
    return out


def diagnostics(idx: dict, checkpoints: list[str], seeds: list[int]) -> dict[str, Any]:
    rows = {}
    for c in checkpoints:
        per: dict[str, Any] = {}
        for arm in ("R0", "R1", "R2", "R3"):
            for cap in ("static", "threshold", "replay"):
                recs = [r for r in (idx.get((c, arm, cap, FAMILY, s)) for s in seeds) if r is not None]
                if not recs:
                    continue
                dec = sum(r["instrumentation"]["n_decisions"] for r in recs)
                inel = sum(r["instrumentation"]["n_orig_ineligible"] for r in recs)
                fb = sum(r["instrumentation"]["router_fallbacks"] for r in recs)
                per[f"{arm}_{cap}"] = {"episodes": len(recs), "ineligible_pick_rate": inel / dec if dec else None,
                                       "fallback_rate": fb / sum(r["n_requests"] for r in recs),
                                       "n_orig_ineligible": inel}
        rows[c] = per
    return rows


def run_analysis(records: Path, expected_k: int, label: str, n_boot: int = fs.N_BOOT) -> dict[str, Any]:
    idx, problems = load_index(records)
    checkpoints = sorted({k[0] for k in idx}, key=ckpt_order)
    seeds = sorted({k[4] for k in idx if k[3] == FAMILY})
    out: dict[str, Any] = {"label": label, "records": str(records), "checkpoints": checkpoints, "seeds": seeds,
                           "expected_k": expected_k, "problems": problems, "n_boot": n_boot}
    if len(checkpoints) != expected_k:
        problems.append(f"expected {expected_k} checkpoints, found {len(checkpoints)}")
    if label == "confirmatory" and len(seeds) != SEED_COUNT:
        problems.append(f"expected {SEED_COUNT} worker_failures seeds, found {len(seeds)}")

    # ---------------------------------------------------------------- confirmatory family
    results: list[fs.TestResult] = []
    for tid, (contrast, metric, stat, direction, boundary) in TESTS.items():
        a, b = paired_matrix(idx, contrast, metric, checkpoints, seeds)
        if np.isnan(a).any() or np.isnan(b).any():
            problems.append(f"{tid}: {int(np.isnan(a).sum() + np.isnan(b).sum())} missing paired cells")
            a = np.where(np.isnan(a), np.nanmean(a), a)  # analysis is invalid; flagged above, never silently used
            b = np.where(np.isnan(b), np.nanmean(b), b)
        results.append(fs.run_test(tid, a, b, stat, direction, boundary, n_boot=n_boot))
    fs.apply_holm_and_pass_rule(results)
    tests = {r.test_id: r.__dict__ for r in results}
    out["tests"] = tests

    # ---------------------------------------------------------------- harm flags
    harm: dict[str, dict[str, Any]] = {}
    for h, metrics in HARM_SCOPE.items():
        harm[h] = {}
        for m in metrics:
            a, b = paired_matrix(idx, h, m, checkpoints, seeds)
            margin, rel = HARM_MARGINS[m]
            harm[h][m] = fs.harm_flag(a, b, margin, rel, n_boot=n_boot)
    out["harm"] = harm

    # ---------------------------------------------------------------- topology (D2)
    topo = topology_check(idx, checkpoints, seeds)
    out["topology"] = topo
    topo_pass = bool(topo.get("R1", {}).get("passed", False))

    # ---------------------------------------------------------------- acceptance
    acc: dict[str, Any] = {}
    for h in ("H1s", "H1t", "H2", "H3", "H4"):
        req = {"H1s": ["H1s.success_sup", "H1s.p99_ni"], "H1t": ["H1t.success_sup", "H1t.p99_ni"],
               "H2": ["H2.success_sup"], "H3": ["H3.success_ni", "H3.p99_ni"], "H4": ["H4.success_sup"]}[h]
        conds: dict[str, bool] = {f"test {t} passed": bool(tests[t]["passed"]) for t in req}
        no_harm = not any(v["flag"] for v in harm[h].values())
        if h in ("H1s", "H1t", "H2"):
            sup = tests[f"{h}.success_sup"]
            conds["point estimate >= +0.005 (D3)"] = sup["estimate"] >= D3_MIN_EFFECT
            conds["lower bound > 0 (D3)"] = sup["bound_one_sided"] > 0
        if h in ("H1s", "H1t"):
            sup = tests[f"{h}.success_sup"]
            conds[">= 13 of 16 checkpoints favourable"] = sup["n_favourable"] >= 13
        conds["no harm flag"] = no_harm
        accepted = all(conds.values())
        if accepted:
            verdict = "accepted"
        elif h in ("H1s", "H1t"):
            sup = tests[f"{h}.success_sup"]
            verdict = "not accepted" if (sup["bound_one_sided"] <= 0 or sup["n_unfavourable"] >= 5) else "inconclusive"
        else:
            verdict = "not accepted"
        entry = {"verdict": verdict, "conditions": conds}
        if h == "H2":
            entry["separate_claim_H2.p99_sup"] = "passed" if tests["H2.p99_sup"]["passed"] else "not passed"
        if h == "H4":
            entry["separate_claim_H4.p99_sup"] = "passed" if tests["H4.p99_sup"]["passed"] else "not passed"
            entry["interpretation"] = ("action-controlled sensitivity comparison (D2 topology check passed)" if topo_pass
                                       else "action replay did not hold topology: no direct-effect interpretation")
        acc[h] = entry
    out["acceptance"] = acc
    ok = {h: acc[h]["verdict"] == "accepted" for h in acc}
    out["interpretation"] = {
        "evidence_vs_uniform_random_fallback": ok["H1s"] or ok["H1t"],
        "evidence_vs_configuration_informed_priority": ok["H2"],
        "non_inferiority_to_load_aware_baseline": ok["H3"],
        "policy_ranking_adds_value": ok["H2"] and ok["H3"],
        "random_fallback_gain_without_priority_advantage": ok["H1s"] and not ok["H2"],
        "non_inferiority_not_established": not ok["H3"],
        "action_controlled_sensitivity": ok["H4"] and topo_pass,
        "consistent_with_scaling_contribution": ok["H1t"] and not ok["H4"] and topo_pass,
        "not_interpretable_H4": not topo_pass,
    }

    # ---------------------------------------------------------------- secondary (Holm within metric)
    arms = ["R0", "R1", "R2", "R3"]
    sec_contrasts = [((x, cap), (y, cap)) for cap in ("static", "threshold") for i, x in enumerate(arms)
                     for y in arms[i + 1:]]
    sec_contrasts = [(bb, aa) for aa, bb in sec_contrasts]  # A = later arm (R1..R3), B = earlier
    sec_contrasts += [((x, "replay"), ("R0", "threshold")) for x in ("R1", "R2", "R3")]
    secondary: dict[str, list[dict[str, Any]]] = {}
    for m in ["success_rate", "latency_p99_s"] + SECONDARY:
        rows: list[dict[str, Any]] = []
        for ac, bc in sec_contrasts:
            aa, bb = generic_matrix(idx, ac, bc, m, checkpoints, seeds)
            if np.isnan(aa).any() or np.isnan(bb).any():
                continue
            x = fs.checkpoint_values(aa, bb, "delta")
            p_two = min(1.0, 2 * min(fs.sign_flip_p(x, "greater"), fs.sign_flip_p(x, "less")))
            boot = fs.hierarchical_bootstrap(aa, bb, "delta", n_boot=n_boot)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append({"A": f"{ac[0]}_{ac[1]}", "B": f"{bc[0]}_{bc[1]}", "estimate": float(x.mean()),
                         "ci95": [float(lo), float(hi)], "p_two_sided": p_two,
                         "between_checkpoint_sd": float(np.std(x, ddof=1)) if len(x) > 1 else None,
                         "n_positive": int(np.sum(x > 0)), "n_negative": int(np.sum(x < 0))})
        for r, pa in zip(rows, fs.holm([float(r["p_two_sided"]) for r in rows]), strict=True):
            r["p_holm_within_metric"] = pa
        secondary[m] = rows
    out["secondary"] = secondary

    # ---------------------------------------------------------------- exploratory
    explo: dict[str, Any] = {"p99_log_ratio": {}, "conditional_fallback": {}}
    for contrast, metric, _s, _d, _b in TESTS.values():
        if metric != "latency_p99_s":
            continue
        a, b = paired_matrix(idx, contrast, metric, checkpoints, seeds)
        if np.isnan(a).any() or np.isnan(b).any() or (a <= 0).any() or (b <= 0).any():
            continue
        x = fs.checkpoint_values(a, b, "logratio")
        boot = fs.hierarchical_bootstrap(a, b, "logratio", n_boot=n_boot)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        explo["p99_log_ratio"][contrast] = {"mean_log_ratio": float(x.mean()), "ci95": [float(lo), float(hi)],
                                            "p_two_sided": min(1.0, 2 * min(fs.sign_flip_p(x, "greater"),
                                                                            fs.sign_flip_p(x, "less"))),
                                            "log_1_10": math.log(1.10)}
    for contrast, (arm_a, arm_b, cap_a, cap_b) in CONTRASTS.items():
        keep = []
        for i, c in enumerate(checkpoints):
            n_inel = sum(int(r["instrumentation"]["n_orig_ineligible"])
                         for s in seeds for r in (idx.get((c, arm_a, cap_a, FAMILY, s)), idx.get((c, arm_b, cap_b, FAMILY, s)))
                         if r is not None)
            if n_inel > 0:
                keep.append(i)
        a, b = paired_matrix(idx, contrast, "success_rate", checkpoints, seeds)
        cf: dict[str, Any] = {"checkpoints_included": len(keep), "of": len(checkpoints)}
        if keep and not (np.isnan(a[keep]).any() or np.isnan(b[keep]).any()):
            x = fs.checkpoint_values(a[keep], b[keep], "delta")
            cf["success_rate_delta_mean"] = float(x.mean())
            cf["p_one_sided_greater"] = fs.sign_flip_p(x, "greater")
        explo["conditional_fallback"][contrast] = cf
    out["exploratory"] = explo
    out["diagnostics"] = diagnostics(idx, checkpoints, seeds)
    out["valid"] = not problems
    return out


def fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}g}" if abs(x) < 1e-3 and x != 0 else f"{x:.{nd}f}"
    return str(x)


def render_markdown(res: dict[str, Any]) -> str:
    conf = res["label"] == "confirmatory"
    L = [f"# Fallback-ranking follow-up: {res['label']} analysis", ""]
    L.append(f"Registration version 1.0. Records: `{res['records']}`. Checkpoints (K = {len(res['checkpoints'])}): "
             + ", ".join(res["checkpoints"]) + f". Seeds per checkpoint: {len(res['seeds'])}. "
             f"Bootstrap resamples: {res['n_boot']}.")
    L.append("")
    if not conf:
        L += ["**All results in this report are exploratory** (not the confirmatory checkpoint population).", ""]
    if res["problems"]:
        L += ["**Analysis problems (results invalid until resolved):**", ""] + [f"* {p}" for p in res["problems"]] + [""]
    L += ["## Confirmatory tests (one-sided, Holm over 10, alpha 0.025)", "",
          "| test | statistic | boundary | estimate | one-sided 97.5 % bound | p (exact) | p (Holm) | favourable | unfavourable | passed |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for tid, t in res["tests"].items():
        L.append(f"| {tid} | {t['statistic']} ({'>' if t['direction'] == 'greater' else '<'}) | {t['boundary']:+g} | "
                 f"{fmt(t['estimate'])} | {fmt(t['bound_one_sided'])} | {fmt(t['p_one_sided'])} | {fmt(t['p_holm'])} | "
                 f"{t['n_favourable']} | {t['n_unfavourable']} | {'yes' if t['passed'] else 'no'} |")
    L += ["", "Delta is A - B in absolute units; rho is Delta divided by the comparator mean; favourable means in the "
          "direction of H1 relative to 0.", "", "## Acceptance", "", "| hypothesis | verdict | unmet conditions |", "|---|---|---|"]
    for h, a in res["acceptance"].items():
        unmet = [k for k, v in a["conditions"].items() if not v]
        L.append(f"| {h} | **{a['verdict']}** | {'; '.join(unmet) if unmet else 'none'} |")
    for h in ("H2", "H4"):
        k = f"separate_claim_{h}.p99_sup"
        L.append("")
        L.append(f"Separate confirmatory claim {h}.p99_sup: {res['acceptance'][h][k]}.")
    L += ["", f"H4 interpretation: {res['acceptance']['H4']['interpretation']}.", "", "Registered interpretation flags:", ""]
    L += [f"* {k}: {'yes' if v else 'no'}" for k, v in res["interpretation"].items()]
    L += ["", "## Harm guards", "", "| hypothesis | metric | statistic | estimate | 95 % CI | margin | flag |", "|---|---|---|---|---|---|---|"]
    for h, ms in res["harm"].items():
        for m, v in ms.items():
            L.append(f"| {h} | {m} | {v['statistic']} | {fmt(v['estimate'])} | [{fmt(v['ci95'][0])}, {fmt(v['ci95'][1])}] | "
                     f"{v['margin']:+g} | {'HARM' if v['flag'] else 'no'} |")
    L += ["", "## D2 topology manipulation check", ""]
    for arm, t in res["topology"].items():
        L.append(f"* {arm} replay ({t['episodes']} episodes): median post-divergence agreement "
                 f"{fmt(t['median_post_divergence_agreement'])} %, median whole-episode {fmt(t['median_whole_episode_agreement'])} %, "
                 f"below 90 % post-divergence {fmt(100 * t['share_below_90_post_divergence'])} %, no-divergence pairs "
                 f"{t['no_divergence_pairs']}, episodes with missing snapshots {t['episodes_with_missing_snapshots']}, "
                 f"replay-created empty-pool ticks {t['replay_created_empty_pool_ticks']}"
                 + (f"; **check {'passed' if t['passed'] else 'failed'}** (threshold 90 %)" if "passed" in t else ""))
    L += ["", "## Secondary contrasts (worker_failures; Holm within each metric; two-sided)", ""]
    for m, rows in res["secondary"].items():
        L += [f"### {m}", "", "| A | B | Delta | 95 % CI | p | p (Holm) | +/- checkpoints |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['A']} | {r['B']} | {fmt(r['estimate'])} | [{fmt(r['ci95'][0])}, {fmt(r['ci95'][1])}] | "
                     f"{fmt(r['p_two_sided'])} | {fmt(r['p_holm_within_metric'])} | {r['n_positive']}/{r['n_negative']} |")
        L.append("")
    L += ["## Exploratory analyses", "", "p99 log-ratio sensitivity (log(1.10) = 0.0953 is the descriptive counterpart of the +10 % margin):", ""]
    for c, v in res["exploratory"]["p99_log_ratio"].items():
        L.append(f"* {c}: mean log ratio {fmt(v['mean_log_ratio'])}, 95 % CI [{fmt(v['ci95'][0])}, {fmt(v['ci95'][1])}], "
                 f"p {fmt(v['p_two_sided'])}")
    L += ["", "Conditional fallback analysis (checkpoints with at least one ineligible original pick):", ""]
    for c, v in res["exploratory"]["conditional_fallback"].items():
        extra = (f", success-rate Delta {fmt(v['success_rate_delta_mean'])}, one-sided p {fmt(v['p_one_sided_greater'])}"
                 if "success_rate_delta_mean" in v else "")
        L.append(f"* {c}: {v['checkpoints_included']} of {v['of']} checkpoints{extra}")
    L += ["", "## Per-checkpoint diagnostics (worker_failures)", "", "| checkpoint | cell | ineligible-pick rate | fallback rate |", "|---|---|---|---|"]
    for c, cells in res["diagnostics"].items():
        for cell, v in cells.items():
            L.append(f"| {c} | {cell} | {fmt(v['ineligible_pick_rate'])} | {fmt(v['fallback_rate'])} |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expected-k", type=int, default=16)
    ap.add_argument("--label", choices=("confirmatory", "exploratory", "development"), default="confirmatory")
    ap.add_argument("--n-boot", type=int, default=fs.N_BOOT)
    args = ap.parse_args(argv)
    res = run_analysis(Path(args.records), args.expected_k, args.label, n_boot=args.n_boot)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=_finite) + "\n", encoding="utf-8")
    (out / "analysis.md").write_text(render_markdown(res), encoding="utf-8")
    print(f"wrote {out / 'analysis.md'}; valid={res['valid']}")
    for h, a in res["acceptance"].items():
        print(f"  {h}: {a['verdict']}")
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
