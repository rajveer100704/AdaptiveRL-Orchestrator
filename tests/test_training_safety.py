import json
from pathlib import Path

import pytest

from rl.training_utils import check_output, write_sidecar

ROOT = Path(__file__).resolve().parent.parent


def test_training_refuses_to_overwrite_pretrained_checkpoint():
    with pytest.raises(SystemExit):
        check_output(ROOT / "models" / "ppo_v2.zip", force=False)
    with pytest.raises(SystemExit):
        check_output(ROOT / "models" / "ppo_capacity_v1.zip", force=False)


def test_sidecar_records_seed_and_hash(tmp_path):
    ckpt = tmp_path / "m.zip"
    ckpt.write_bytes(b"abc")
    out = write_sidecar(ckpt, {"training_seed": 7})
    meta = json.loads(out.read_text())
    assert meta["training_seed"] == 7 and len(meta["checkpoint_sha256"]) == 64


def test_capacity_training_smoke(tmp_path):
    from rl.train_capacity import train_capacity_model

    out = tmp_path / "cap.zip"
    train_capacity_model(["--seed", "3", "--timesteps", "256", "--output", str(out)])
    assert out.exists() and json.loads(out.with_suffix(".meta.json").read_text())["training_seed"] == 3
