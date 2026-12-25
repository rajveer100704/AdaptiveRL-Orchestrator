"""Checks of the optional activities D11 and D12 of the fallback-ranking follow-up.

* D11 (``fallback_followup_retroactive``): every ``ppo_rank`` (R1) episode on s13 and the frozen
  holdout seeds 7000-7019 is compared with the frozen ``ppo_masked`` record of the same capacity
  setting, scenario and evaluation seed (``benchmarks/results/raw/masked_routing_holdout``, read
  only). Reported: identical metrics, counters, time series and events; per-episode
  ``n_rank_discrepancy`` (argmax(logits) vs argmax(softmax(logits))) and ``n_orig_ineligible``.
  The published masked holdout is unaffected by the rank discrepancy if every pair is identical.
* D12 (``fallback_followup_selfreplay``): every R0 self-replay episode must equal its R0 threshold
  source (metrics, counters, time series, events, decision stream, action sequence, 600 snapshots,
  100 % topology agreement), as in G0. Additionally each re-run source is compared with the
  holdout's R0 threshold record of the same checkpoint and seed (reproducibility across runs).

Writes ``<results-root>/reports/fallback_followup_optional/optional_checks.json``.
Usage: python scripts/check_followup_optional.py [--results-root benchmarks/results/followup] [--only d11|d12]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
FROZEN = REPO / "benchmarks/results/raw/masked_routing_holdout/episodes.jsonl"
SCIENTIFIC = ("metrics", "counters", "timeseries_5s", "events")


def load(p: Path) -> list[dict[str, Any]]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def seed(r: dict[str, Any]) -> int:
    return int(r["seeds"]["evaluation_seed"])


def check_d11(root: Path) -> dict[str, Any]:
    recs = load(root / "raw/fallback_followup_retroactive/episodes.jsonl")
    frozen = {(r["scaler"], r["scenario"], seed(r)): r for r in load(FROZEN) if r["router"] == "ppo_masked"}
    pairs, diffs = [], []
    for r in recs:
        f = frozen.get((r["scaler"], r["scenario"], seed(r)))
        ins = r.get("instrumentation", {})
        fields = ["<no frozen counterpart>"] if f is None else [k for k in SCIENTIFIC if r.get(k) != f.get(k)]
        if f is not None and (r["trace_hash"] != f["trace_hash"] or r["scenario_hash"] != f["scenario_hash"]):
            fields.append("<task hash mismatch>")
        row = {
            "strategy": r["strategy"],
            "scenario": r["scenario"],
            "seed": seed(r),
            "status": r.get("status"),
            "identical": not fields and r.get("status") == "ok",
            "n_rank_discrepancy": ins.get("n_rank_discrepancy"),
            "n_orig_ineligible": ins.get("n_orig_ineligible"),
            "n_override": ins.get("n_override"),
        }
        if f is not None and fields:
            fm, rm = f["metrics"], r["metrics"]
            row["delta_success_rate"] = rm["success_rate"] - fm["success_rate"]
            row["delta_latency_p99_s"] = rm["latency_p99_s"] - fm["latency_p99_s"]
            row["fields"] = fields
            diffs.append(row)
        pairs.append(row)
    return {
        "experiment": "fallback_followup_retroactive",
        "episodes": len(recs),
        "expected": 160,
        "identical_to_frozen_ppo_masked": sum(p["identical"] for p in pairs),
        "episodes_with_rank_discrepancy": sum(1 for p in pairs if p["n_rank_discrepancy"]),
        "total_rank_discrepancies": sum(p["n_rank_discrepancy"] or 0 for p in pairs),
        "episodes_with_ineligible_original_pick": sum(1 for p in pairs if p["n_orig_ineligible"]),
        "non_identical": diffs,
        "published_masked_holdout_affected": bool(diffs),
    }


def check_d12(root: Path) -> dict[str, Any]:
    recs = load(root / "raw/fallback_followup_selfreplay/episodes.jsonl")
    by_key = {r["episode_key"]: r for r in recs}
    replays = [r for r in recs if r.get("replay_source_key")]
    sources = [r for r in recs if not r.get("replay_source_key")]
    bad = []
    for r in replays:
        s = by_key.get(r["replay_source_key"])
        ins, rp = r.get("instrumentation", {}), r.get("instrumentation", {}).get("replay", {})
        checks = {
            "source_present": s is not None,
            "status_ok": r.get("status") == "ok" and s is not None and s.get("status") == "ok",
        }
        if s is not None:
            si = s["instrumentation"]
            checks |= {k: r[k] == s[k] for k in SCIENTIFIC}
            checks |= {
                "decision_stream": ins.get("decision_sha256") == si["decision_sha256"],
                "action_sequence": ins.get("action_sequence_sha256") == si["action_sequence_sha256"],
                "snapshots_600": ins.get("n_snapshots") == 600 and rp.get("n_missing_snapshots") == 0,
                "topology_100": rp.get("topology_agreement_whole_episode") == 100.0,
            }
        failed = [k for k, v in checks.items() if not v]
        if failed:
            bad.append({"strategy": r["strategy"], "key": r["episode_key"], "failed": failed})
    hold = {
        (r["strategy"], r["scenario"], seed(r)): r
        for r in load(root / "raw/fallback_followup_holdout/episodes.jsonl")
        if r["strategy"].endswith("_r0_threshold") and r["scenario"] == "worker_failures"
    }
    src_bad = []
    for s in sources:
        h = hold.get((s["strategy"], s["scenario"], seed(s)))
        fields = ["<no holdout counterpart>"] if h is None else [k for k in SCIENTIFIC if s.get(k) != h.get(k)]
        if h is not None and s["instrumentation"].get("decision_sha256") != h["instrumentation"].get("decision_sha256"):
            fields.append("decision_stream")
        if fields:
            src_bad.append({"strategy": s["strategy"], "seed": seed(s), "fields": fields})
    return {
        "experiment": "fallback_followup_selfreplay",
        "episodes": len(recs),
        "expected": 640,
        "self_replay": {
            "replay_episodes": len(replays),
            "expected": 320,
            "identical": len(replays) - len(bad),
            "mismatches": bad,
            "passed": len(replays) == 320 and not bad,
        },
        "sources_vs_holdout_r0_threshold": {
            "sources": len(sources),
            "expected": 320,
            "identical": len(sources) - len(src_bad),
            "mismatches": src_bad,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default="benchmarks/results/followup")
    ap.add_argument("--only", choices=["d11", "d12"])
    args = ap.parse_args(argv)
    root = REPO / args.results_root
    dest = root / "reports" / "fallback_followup_optional" / "optional_checks.json"
    out: dict[str, Any] = json.loads(dest.read_text(encoding="utf-8")) if dest.exists() else {}
    out["compared_fields"] = list(SCIENTIFIC)
    if args.only in (None, "d11"):
        out["D11"] = check_d11(root)
    if args.only in (None, "d12"):
        out["D12"] = check_d12(root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    summary = {
        k: ({kk: vv for kk, vv in v.items() if kk not in ("non_identical",)} if isinstance(v, dict) else v)
        for k, v in out.items()
    }
    print(json.dumps(summary, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
