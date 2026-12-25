"""G0 gate check of the fallback-ranking follow-up (registration ``go_no_go.G0``).

* regression: every episode of ``fallback_followup_g0_regression`` must equal the frozen
  masked-routing holdout record with the same episode key in every field except run labels
  (experiment, git, run_id, timestamp_utc) and wall-clock timings;
* self-replay: every replay episode of ``fallback_followup_g0_selfreplay`` must equal its R0
  threshold source in metrics, counters, time series, events, decision stream and action sequence,
  with 600 topology snapshots and 100 % topology agreement.

Writes ``benchmarks/results/followup_g0/reports/g0_gate.json`` and exits 1 if the gate fails.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "benchmarks" / "results" / "followup_g0"
FROZEN = REPO / "benchmarks/results/raw/masked_routing_holdout/episodes.jsonl"
LABELS = {"experiment", "git", "run_id", "timestamp_utc", "wall_time_s", "trace_generation_s"}


def load(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> int:
    frozen = {r["episode_key"]: r for r in load(FROZEN)}
    reg = load(ROOT / "raw/fallback_followup_g0_regression/episodes.jsonl")
    reg_bad = []
    for r in reg:
        f = frozen.get(r["episode_key"])
        diff = ["<missing in frozen records>"] if f is None else \
            sorted(k for k in (set(r) | set(f)) - LABELS if r.get(k) != f.get(k))
        if diff or r.get("status") != "ok":
            reg_bad.append({"strategy": r["strategy"], "key": r["episode_key"], "fields": diff})
    sr = load(ROOT / "raw/fallback_followup_g0_selfreplay/episodes.jsonl")
    by_key = {r["episode_key"]: r for r in sr}
    replays = [r for r in sr if r.get("replay_source_key")]
    rep_bad = []
    for r in replays:
        s = by_key.get(r["replay_source_key"])
        ins = r.get("instrumentation", {})
        rp = ins.get("replay", {})
        checks = {
            "source_present": s is not None,
            "status_ok": r.get("status") == "ok" and s is not None and s.get("status") == "ok",
        }
        if s is not None:
            si = s["instrumentation"]
            checks |= {
                "metrics": r["metrics"] == s["metrics"],
                "counters": r["counters"] == s["counters"],
                "timeseries": r["timeseries_5s"] == s["timeseries_5s"],
                "events": r["events"] == s["events"],
                "decision_stream": ins.get("decision_sha256") == si["decision_sha256"],
                "action_sequence": ins.get("action_sequence_sha256") == si["action_sequence_sha256"],
                "snapshots_600": ins.get("n_snapshots") == 600 and rp.get("n_missing_snapshots") == 0,
                "topology_100": rp.get("topology_agreement_whole_episode") == 100.0,
            }
        failed = [k for k, v in checks.items() if not v]
        if failed:
            rep_bad.append({"strategy": r["strategy"], "key": r["episode_key"], "failed": failed})
    passed = len(reg) == 64 and not reg_bad and len(replays) == 10 and not rep_bad
    out = {
        "gate": "G0", "passed": passed,
        "regression": {"episodes": len(reg), "expected": 64, "identical": len(reg) - len(reg_bad), "mismatches": reg_bad},
        "self_replay": {"replay_episodes": len(replays), "expected": 10, "identical": len(replays) - len(rep_bad),
                        "mismatches": rep_bad},
        "compared_excluding": sorted(LABELS),
    }
    dest = ROOT / "reports" / "g0_gate.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "compared_excluding"}, indent=1))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
