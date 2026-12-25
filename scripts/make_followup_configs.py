"""Generate the executable experiment configs of the fallback-ranking follow-up from its registration.

Registration: docs/fallback_ranking_followup_registration.yaml (matrix, seeds, checkpoints, D8,
D10-D12). Inputs are read only; the script writes five YAML files to configs/experiments/:

  fallback_followup_dev.yaml           development, seeds 8000-8004, checkpoints s13 and s40    (400)
  fallback_followup_holdout.yaml       holdout, seeds 9000-9019, 16 confirmatory checkpoints   (5,600)
  fallback_followup_exploratory.yaml   holdout seeds, exploratory checkpoints s11-s13          (1,020)
  fallback_followup_retroactive.yaml   D11: ppo_rank on s13, frozen holdout seeds 7000-7019      (160)
  fallback_followup_selfreplay.yaml    D12: R0 self-replay, 16 checkpoints, seeds 9000-9019     (320 + 320 sources)

Episode counts are computed with the runner's own planning rules (per-strategy scenario filters)
and asserted against the registration. Checkpoint files need not exist (they are trained after G0).

Usage: .venv/Scripts/python scripts/make_followup_configs.py [--check]   (--check: count only, write nothing)
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.runner import (  # noqa: E402
    ExperimentConfig,
    full_dump_for,
    planned_episodes,
    validate_followup_strategies,
)

REGISTRATION = ROOT / "docs" / "fallback_ranking_followup_registration.yaml"
OUT_DIR = ROOT / "configs" / "experiments"
FAMILIES = ["normal_nonstationary", "traffic_burst", "worker_failures", "delayed_provisioning"]
WF = ["worker_failures"]
CONFIRMATORY_SEEDS = list(range(40, 161, 8))  # 16 training seeds
EXPLORATORY = [11, 12, 13]
ARMS = {"r0": "ppo_r0", "r1": "ppo_rank", "r2": "ppo_ll", "r3": "ppo_fixed"}

EXPECTED = {
    "fallback_followup_dev": {"total": 400},
    "fallback_followup_holdout": {"total": 5600, "full_dump": 16 * 11},
    "fallback_followup_exploratory": {"total": 1020, "full_dump": 3 * 11},
    "fallback_followup_retroactive": {"total": 160},
    "fallback_followup_selfreplay": {"total": 640, "replay": 320},
}


def registration_ref() -> dict[str, str]:
    data = REGISTRATION.read_bytes()
    return {"path": REGISTRATION.relative_to(ROOT).as_posix(), "version": "1.0",
            "sha256": hashlib.sha256(data).hexdigest(),
            "sha256_lf": hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()}


def ckpt(seed: int) -> str:
    return f"models/candidates/routing_sim_s{seed}.zip"


def checkpoint_block(seed: int, *, arms_scope: list[str] | None, replay: bool, self_replay: bool,
                     full_dump: list[int] | None) -> dict[str, dict[str, Any]]:
    """Strategies of one checkpoint. ``arms_scope``: scenarios of R1-R3 (None = all families)."""
    key = f"routing_s{seed}"
    out: dict[str, dict[str, Any]] = {}

    def add(name: str, spec: dict[str, Any]) -> None:
        spec = {"router": spec.pop("router"), "routing_checkpoint": key, **spec}
        if full_dump:
            spec["full_dump_seeds"] = list(full_dump)
            spec["full_dump_scenarios"] = list(WF)  # D8: worker_failures only
        out[name] = spec

    for capacity in ("static", "threshold"):
        for arm, router in ARMS.items():
            spec: dict[str, Any] = {"router": router, "scaler": capacity, "groups": [arm, capacity, f"s{seed}"]}
            if arm != "r0" and arms_scope is not None:
                spec["scenarios"] = list(arms_scope)
            add(f"s{seed}_{arm}_{capacity}", spec)
    if replay:
        for arm in ("r1", "r2", "r3"):
            add(f"s{seed}_{arm}_replay", {"router": ARMS[arm], "scaler": "replay",
                                          "replay_source": f"s{seed}_r0_threshold", "scenarios": list(WF),
                                          "groups": [arm, "replay", f"s{seed}"]})
    if self_replay:
        add(f"s{seed}_r0_selfreplay", {"router": "ppo_r0", "scaler": "replay",
                                       "replay_source": f"s{seed}_r0_threshold", "scenarios": list(WF),
                                       "groups": ["r0", "self_replay", f"s{seed}"]})
    return out


def hll_block() -> dict[str, dict[str, Any]]:
    # instrument: true so every threshold episode (H_LL included) carries 600 topology snapshots
    return {"hll_static": {"router": "least_loaded", "scaler": "static", "instrument": True, "groups": ["h_ll", "static"]},
            "hll_threshold": {"router": "least_loaded", "scaler": "threshold", "instrument": True,
                              "groups": ["h_ll", "threshold"]}}


def comparisons_for(seeds: list[int]) -> list[list[str]]:
    """Per-checkpoint descriptive paired comparisons (registration: per_checkpoint_descriptive)."""
    out = []
    for s in seeds:
        out += [[f"s{s}_r1_static", f"s{s}_r0_static"], [f"s{s}_r1_threshold", f"s{s}_r0_threshold"],
                [f"s{s}_r1_static", f"s{s}_r3_static"], [f"s{s}_r1_static", f"s{s}_r2_static"],
                [f"s{s}_r1_replay", f"s{s}_r0_threshold"]]
    return out


def base(name: str, description: str, scenarios: list[str], start: int, count: int,
         checkpoints: dict[str, str], strategies: dict[str, Any], comparisons: list[list[str]]) -> dict[str, Any]:
    return {"name": name, "description": description, "registration": registration_ref(),
            "scenarios": scenarios, "evaluation_seeds": {"start": start, "count": count},
            "checkpoints": checkpoints, "strategies": strategies, "comparisons": comparisons,
            "workers": 1, "save_request_traces": False}


def build_configs() -> dict[str, dict[str, Any]]:
    configs: dict[str, dict[str, Any]] = {}

    # development (G2): full arm-by-family identity check, s13 and confirmatory seed 40
    strategies: dict[str, Any] = {}
    for s in (13, 40):
        strategies.update(checkpoint_block(s, arms_scope=None, replay=True, self_replay=True, full_dump=None))
    strategies.update(hll_block())
    configs["fallback_followup_dev"] = base(
        "fallback_followup_dev", "Fallback follow-up development (G2), seeds 8000-8004, checkpoints s13 and s40",
        FAMILIES, 8000, 5, {f"routing_s{s}": ckpt(s) for s in (13, 40)}, strategies, [])

    # confirmatory holdout (Option M)
    strategies = {}
    for s in CONFIRMATORY_SEEDS:
        strategies.update(checkpoint_block(s, arms_scope=WF, replay=True, self_replay=False, full_dump=[9000]))
    strategies.update(hll_block())
    configs["fallback_followup_holdout"] = base(
        "fallback_followup_holdout", "Fallback follow-up confirmatory holdout, 16 checkpoints, seeds 9000-9019",
        FAMILIES, 9000, 20, {f"routing_s{s}": ckpt(s) for s in CONFIRMATORY_SEEDS}, strategies,
        comparisons_for(CONFIRMATORY_SEEDS))

    # exploratory checkpoints s11-s13 (D10: replay included), never pooled with the confirmatory set
    strategies = {}
    for s in EXPLORATORY:
        strategies.update(checkpoint_block(s, arms_scope=WF, replay=True, self_replay=False, full_dump=[9000]))
    configs["fallback_followup_exploratory"] = base(
        "fallback_followup_exploratory", "Fallback follow-up exploratory checkpoints s11-s13, seeds 9000-9019",
        FAMILIES, 9000, 20, {f"routing_s{s}": ckpt(s) for s in EXPLORATORY}, strategies,
        comparisons_for(EXPLORATORY))

    # D11: retroactive R1 check on the frozen masked-routing holdout tasks (separate results root)
    configs["fallback_followup_retroactive"] = base(
        "fallback_followup_retroactive", "D11 retroactive ppo_rank (R1) check, s13, frozen holdout seeds 7000-7019",
        FAMILIES, 7000, 20, {"routing": ckpt(13)},
        {"s13_r1_static": {"router": "ppo_rank", "scaler": "static", "groups": ["r1", "static"]},
         "s13_r1_threshold": {"router": "ppo_rank", "scaler": "threshold", "groups": ["r1", "threshold"]}}, [])

    # D12: holdout R0 self-replay; sources are re-run here as infrastructure episodes
    strategies = {}
    for s in CONFIRMATORY_SEEDS:
        key = f"routing_s{s}"
        strategies[f"s{s}_r0_threshold"] = {"router": "ppo_r0", "routing_checkpoint": key, "scaler": "threshold",
                                            "groups": ["r0", "threshold", "infrastructure_source", f"s{s}"]}
        strategies[f"s{s}_r0_selfreplay"] = {"router": "ppo_r0", "routing_checkpoint": key, "scaler": "replay",
                                             "replay_source": f"s{s}_r0_threshold",
                                             "groups": ["r0", "self_replay", f"s{s}"]}
    configs["fallback_followup_selfreplay"] = base(
        "fallback_followup_selfreplay", "D12 holdout R0 self-replay, 16 checkpoints, worker_failures, seeds 9000-9019",
        WF, 9000, 20, {f"routing_s{s}": ckpt(s) for s in CONFIRMATORY_SEEDS}, strategies, [])
    return configs


def count_episodes(raw: dict[str, Any]) -> dict[str, int]:
    """Planned episodes with the runner's own rules (scenario filters), without touching checkpoints."""
    validate_followup_strategies(raw)
    exp = ExperimentConfig(path=Path(f"{raw['name']}.yaml"), raw=raw)
    eps = planned_episodes(exp)
    strat = exp.strategies
    return {
        "total": len(eps),
        "replay": sum(1 for _, _, s in eps if strat[s]["scaler"] == "replay"),
        "full_dump": sum(1 for scen, seed, s in eps if full_dump_for(strat[s], scen, seed)),
    }


HEADER = """# GENERATED by scripts/make_followup_configs.py - do not edit by hand; regenerate instead.
# Executable config of the eligible-pool fallback follow-up.
# Registration: {path} (version {version})
#   sha256    {sha256}
#   sha256_lf {sha256_lf}
# {note}
# Planned episodes: {counts}
"""

NOTES = {
    "fallback_followup_dev": "Development seeds 8000-8004: pipeline completeness, identity (G2) and manipulation checks only.",
    "fallback_followup_holdout": "Confirmatory holdout (Option M). Checkpoints are trained after G0; hashes frozen by amendment first.",
    "fallback_followup_exploratory": "Exploratory checkpoints s11-s13 (D10); never pooled with the confirmatory population.",
    "fallback_followup_retroactive": "Optional D11; run in its own --results-root; must not touch the frozen holdout.",
    "fallback_followup_selfreplay": ("Optional D12; own --results-root. The 320 R0 threshold source episodes are additional "
                                     "infrastructure episodes (a replay needs its source in the same experiment)."),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="count episodes only; write nothing")
    args = ap.parse_args(argv)
    configs = build_configs()
    ok = True
    for name, raw in configs.items():
        counts = count_episodes(raw)
        for k, v in EXPECTED[name].items():
            if counts[k] != v:
                ok = False
                print(f"MISMATCH {name}: {k} = {counts[k]}, registration {v}")
        print(f"{name}: {counts['total']} episodes ({counts['replay']} replay, {counts['full_dump']} full dump)")
        if not args.check:
            ref = raw["registration"]
            text = HEADER.format(note=NOTES[name], counts=counts, **ref) + yaml.safe_dump(raw, sort_keys=False, width=120)
            (OUT_DIR / f"{name}.yaml").write_text(text, encoding="utf-8", newline="\n")
    if not ok:
        print("episode counts do not match the registration")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
