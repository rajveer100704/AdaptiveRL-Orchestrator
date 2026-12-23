"""G1: validate the 16 confirmatory checkpoints against the registered exclusion rules.

Registration ``checkpoints.exclusion_rules.allowed_reasons_only`` - a checkpoint is valid only if:

* its training process completed (``models/candidates/followup_training_log.jsonl``);
* it loads as a 20-dim (obs v2), Discrete(3) routing policy with finite weights;
* its ``meta.json`` exists and is consistent with the requested seed (training_seed S, vec-env
  seeds S..S+7) and with ``vec_env: DummyVecEnv``, and records the checkpoint's sha256.

Nothing about evaluation performance is read. Writes
``models/candidates/followup_checkpoint_validation.json`` and prints the amendment entry (paths,
sha256, LF-independent because binary) to be recorded in the registration. Exit 1 if any is invalid.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rl.policies import NumpyMlpPolicy, sha256_file  # noqa: E402
from rl.sim_env import ROUTING_OBS_V2_DIM  # noqa: E402

SEEDS = list(range(40, 161, 8))
CAND = REPO / "models" / "candidates"


def validate(seed: int, completed: set[int]) -> dict:
    zp = CAND / f"routing_sim_s{seed}.zip"
    mp = CAND / f"routing_sim_s{seed}.meta.json"
    out: dict = {"seed": seed, "path": zp.relative_to(REPO).as_posix(), "problems": []}
    if seed not in completed:
        out["problems"].append("no completed training run in followup_training_log.jsonl")
    if not zp.exists():
        out["problems"].append("checkpoint missing")
        return out
    out["sha256"] = sha256_file(zp)
    try:
        pol = NumpyMlpPolicy.from_sb3(zp)
        if pol.obs_dim != ROUTING_OBS_V2_DIM or pol.action_nvec != [3]:
            out["problems"].append(f"not a v2 Discrete(3) routing policy (obs {pol.obs_dim}, actions {pol.action_nvec})")
        arrays = [a for wb in pol.weights for a in wb] + [pol.action_w, pol.action_b]
        if not all(np.all(np.isfinite(a)) for a in arrays):
            out["problems"].append("non-finite weights")
        out["sanity_action"] = pol.act(np.zeros(ROUTING_OBS_V2_DIM, dtype=np.float32))[0]
    except Exception as exc:  # loading failure is an allowed exclusion reason
        out["problems"].append(f"failed to load: {type(exc).__name__}: {exc}")
    if not mp.exists():
        out["problems"].append("meta.json missing")
        return out
    meta = json.loads(mp.read_text(encoding="utf-8"))
    checks = {
        "training_seed": meta.get("training_seed") == seed,
        "vec_env_seeds": meta.get("vec_env_seeds") == list(range(seed, seed + 8)),
        "vec_env": meta.get("vec_env") == "DummyVecEnv",
        "kind": meta.get("kind") == "routing",
        "obs_version": meta.get("obs_version") == "v2",
        "total_timesteps": meta.get("total_timesteps") == 303104,
        "checkpoint_sha256": meta.get("checkpoint_sha256") == out["sha256"],
    }
    out["problems"] += [f"meta.json inconsistent: {k}" for k, ok in checks.items() if not ok]
    out["meta"] = {k: meta.get(k) for k in ("trained_utc", "packages", "wall_time_s", "vec_env", "total_timesteps")}
    return out


def main() -> int:
    log = CAND / "followup_training_log.jsonl"
    completed = set()
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            if e.get("status") == "complete":
                completed.add(int(e["seed"]))
    rows = [validate(s, completed) for s in SEEDS]
    valid = all(not r["problems"] for r in rows)
    res = {"gate": "G1", "valid": valid, "checkpoints": rows}
    (CAND / "followup_checkpoint_validation.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        print(f"s{r['seed']}: {'OK' if not r['problems'] else 'INVALID ' + '; '.join(r['problems'])} {r.get('sha256', '')}")
    print("G1 valid:", valid)
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
