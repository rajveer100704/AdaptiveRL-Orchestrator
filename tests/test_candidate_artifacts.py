"""Integrity of the Phase 2 candidate checkpoints and their sidecars (skipped if absent)."""

import json
import re
from pathlib import Path

import pytest

from rl.policies import checkpoint_metadata, sha256_file

CAND = Path(__file__).resolve().parent.parent / "models" / "candidates"
ZIPS = sorted(CAND.glob("*.zip")) if CAND.exists() else []


@pytest.mark.skipif(not ZIPS, reason="no candidate checkpoints")
@pytest.mark.parametrize("path", ZIPS, ids=[p.stem for p in ZIPS])
def test_candidate_hash_matches_sidecar_and_name(path):
    meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["checkpoint_sha256"] == sha256_file(path)
    seed = int(re.search(r"_s(\d+)$", path.stem).group(1))
    assert meta["training_seed"] == seed
    assert meta["kind"] == path.stem.split("_")[0]  # routing_sim_s11 -> routing
    assert meta["obs_version"] == "v2" and meta["env_version"].startswith("sim-env-")
    # the runner's identity sees the same hash and the v2 flag (cache keys depend on both)
    from evaluation.runner import checkpoint_identity

    ident = checkpoint_identity(checkpoint_metadata(path))
    assert ident.startswith(meta["checkpoint_sha256"] + "+")
    assert path.with_suffix(".progress.csv").exists()


def test_tampered_sidecar_is_detectable(tmp_path):
    if not ZIPS:
        pytest.skip("no candidate checkpoints")
    src = ZIPS[0]
    dst = tmp_path / src.name
    dst.write_bytes(src.read_bytes() + b"\0")  # different bytes, same sidecar
    meta = json.loads(src.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["checkpoint_sha256"] != sha256_file(dst)
