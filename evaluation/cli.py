"""Command line interface: ``python -m evaluation <command> ...`` (run from the repository root).

Commands
--------
run        run (or resume) an experiment; reuses cached episodes with identical identity
aggregate  build aggregated CSV/JSON tables and paired statistics from raw records
report     aggregate + generate figures and the Markdown research report
all        run + report
checkpoints  print hash / space / provenance of the PPO checkpoints
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", required=True, help="experiment YAML, e.g. configs/experiments/smoke.yaml")
    p.add_argument("--seeds", type=int, default=None, help="override number of evaluation seeds")
    p.add_argument("--results-root", default=None, help="results root (default benchmarks/results)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("run", "all"):
        p = sub.add_parser(name)
        _add_common(p)
        p.add_argument("--workers", type=int, default=None, help="worker processes (default from config)")
        p.add_argument("--save-request-traces", action="store_true", default=None,
                       help="store per-request outcomes in raw records (large)")
    for name in ("aggregate", "report"):
        p = sub.add_parser(name)
        _add_common(p)
    p = sub.add_parser("checkpoints")
    p.add_argument("paths", nargs="*", default=["models/ppo_v2.zip", "models/ppo_capacity_v1.zip", "models/ppo_v1.zip"])
    args = parser.parse_args(argv)

    if args.cmd == "checkpoints":
        from rl.policies import checkpoint_metadata

        for p in args.paths:
            from stable_baselines3 import PPO

            model = PPO.load(p, device="cpu")
            meta = checkpoint_metadata(p, model)
            meta.pop("system_info", None)
            print(json.dumps(meta, indent=2))
        return 0

    from evaluation.runner import RESULTS_ROOT, run_experiment

    root = Path(args.results_root) if args.results_root else RESULTS_ROOT
    if args.cmd in ("run", "all"):
        res = run_experiment(args.config, workers=args.workers, seeds=args.seeds, results_root=root,
                             save_request_traces=args.save_request_traces)
        if res["errors"]:
            print(f"WARNING: {res['errors']} episodes failed; see raw records", file=sys.stderr)
    if args.cmd in ("aggregate", "report", "all"):
        from evaluation.aggregate import aggregate_experiment

        agg = aggregate_experiment(args.config, seeds=args.seeds, results_root=root)
        if args.cmd in ("report", "all"):
            from evaluation.report import write_report

            write_report(agg)
    return 0
