"""Shared helpers for reproducible training runs (seed handling, safe output, provenance)."""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import platform
import sys
from importlib import metadata
from pathlib import Path
from typing import Any


def training_parser(description: str, default_output: str, default_steps: int) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--seed", type=int, default=0, help="training seed (recorded in the .meta.json sidecar)")
    p.add_argument("--timesteps", type=int, default=default_steps)
    p.add_argument("--output", default=default_output,
                   help="output checkpoint path; existing files are never overwritten unless --force")
    p.add_argument("--force", action="store_true", help="allow overwriting an existing checkpoint")
    return p


def check_output(path: str | Path, force: bool) -> Path:
    path = Path(path)
    if path.exists() and not force:
        raise SystemExit(f"refusing to overwrite existing checkpoint {path}; choose --output or pass --force")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_sidecar(model_path: Path, info: dict[str, Any]) -> Path:
    """Write ``<checkpoint>.meta.json`` read by rl.policies.checkpoint_metadata."""
    from rl.policies import sha256_file

    versions = {}
    for pkg in ("stable-baselines3", "torch", "gymnasium", "numpy"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    meta = {
        "trained_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "checkpoint_sha256": sha256_file(model_path),
        "python": sys.version.split()[0],
        "os": platform.platform(),
        "packages": versions,
        **info,
    }
    out = model_path.with_suffix(".meta.json")
    out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out
