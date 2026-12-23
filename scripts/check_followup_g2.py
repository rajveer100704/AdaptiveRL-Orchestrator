"""G2 gate check of the fallback-ranking follow-up (registration ``go_no_go.G2_development``).

* 400 development episodes complete, 0 errors;
* manipulation checks computable: every threshold/replay episode has 600 snapshots, every replay
  episode has a replay block with topology agreement, self-replay identical to its source;
* in the three non-worker-failure families R1, R2 and R3 are bit-identical to R0 (all metrics and
  the decision-stream hash) for both development checkpoints and both capacity designs.

Writes ``<results-root>/reports/fallback_followup_dev/g2_gate.json``; exit 1 if the gate fails.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default="benchmarks/results/followup")
    args = ap.parse_args()
    root = REPO / args.results_root
    path = root / "raw/fallback_followup_dev/episodes.jsonl"
    recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    latest = {r["episode_key"]: r for r in recs}
    recs = list(latest.values())
    errors = [r["episode_key"] for r in recs if r.get("status") != "ok"]
    problems: list[str] = []
    if len(recs) != 400:
        problems.append(f"expected 400 episodes, found {len(recs)}")
    if errors:
        problems.append(f"{len(errors)} error episodes")
    cell = {}
    for r in recs:
        ins = r.get("instrumentation") or {}
        ck = r["strategy_spec"].get("routing_checkpoint", "hll")
        cap = r["scaler"]
        cell[(ck, ins.get("arm", "H_LL"), cap, r["scenario"], r["seeds"]["evaluation_seed"])] = r
        if cap in ("threshold", "replay") and ins.get("n_snapshots") != 600:
            problems.append(f"{r['strategy']}/{r['scenario']}/{r['seeds']['evaluation_seed']}: {ins.get('n_snapshots')} snapshots")
        if cap == "replay":
            rp = ins.get("replay") or {}
            if "topology_agreement_post_divergence" not in rp or rp.get("n_missing_snapshots", 1) != 0:
                problems.append(f"{r['strategy']}: replay manipulation check not computable")
            if ins.get("arm") == "R0" and not (rp.get("no_divergence") and rp.get("topology_agreement_whole_episode") == 100.0):
                problems.append(f"{r['strategy']}/{r['seeds']['evaluation_seed']}: R0 self-replay not identical to source")
    identity = {"compared": 0, "identical": 0, "mismatches": []}
    for (ck, arm, cap, scen, seed), r in cell.items():
        if arm not in ("R1", "R2", "R3") or scen == "worker_failures" or cap == "replay":
            continue
        r0 = cell.get((ck, "R0", cap, scen, seed))
        identity["compared"] += 1
        same = (r0 is not None and r["metrics"] == r0["metrics"]
                and r["instrumentation"]["decision_sha256"] == r0["instrumentation"]["decision_sha256"])
        if same:
            identity["identical"] += 1
        else:
            identity["mismatches"].append(f"{ck} {arm} {cap} {scen} {seed}")
    if identity["compared"] == 0 or identity["mismatches"]:
        problems.append(f"non-worker-failure identity: {identity['identical']}/{identity['compared']} identical")
    out = {"gate": "G2", "passed": not problems, "episodes": len(recs), "errors": len(errors),
           "non_worker_failure_identity": identity, "problems": problems}
    dest = root / "reports/fallback_followup_dev/g2_gate.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "problems"}, indent=1))
    for p in problems[:20]:
        print("PROBLEM:", p)
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
