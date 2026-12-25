"""G1: train the 16 confirmatory routing checkpoints of the fallback-ranking follow-up.

Registration ``checkpoints.confirmatory_population``: seeds 40, 48, ..., 160, each
``python -m rl.train_sim --kind routing --seed S --timesteps 300000 --vec dummy``, one at a time.

Registered resource safeguards (``execution.safeguards``) are checked before every seed: start only
with >= 3 GB free disk and >= 1.5 GB available RAM. Nothing is ever deleted to make room; an
existing checkpoint is never overwritten (it is skipped and reported). Usage::

    .venv/Scripts/python scripts/train_followup_checkpoints.py [--seeds 40 48 ...]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEEDS = list(range(40, 161, 8))
MIN_DISK_GB = 3.0
MIN_RAM_GB = 1.5
LOG = REPO / "models" / "candidates" / "followup_training_log.jsonl"


def available_ram_gb() -> float:
    if sys.platform == "win32":
        class MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MemStatus()
        st.dwLength = ctypes.sizeof(MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))  # type: ignore[attr-defined]
        return st.ullAvailPhys / 1024**3
    with open("/proc/meminfo") as f:
        info = {line.split(":")[0]: int(line.split()[1]) for line in f}
    return info["MemAvailable"] / 1024**2


def log(entry: dict) -> None:
    entry["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(json.dumps(entry), flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    args = ap.parse_args()
    for seed in args.seeds:
        out = REPO / "models" / "candidates" / f"routing_sim_s{seed}.zip"
        if out.exists():
            log({"seed": seed, "status": "skipped_exists", "output": out.relative_to(REPO).as_posix()})
            continue
        disk = shutil.disk_usage(REPO).free / 1024**3
        ram = available_ram_gb()
        if disk < MIN_DISK_GB or ram < MIN_RAM_GB:
            log({"seed": seed, "status": "blocked_by_safeguard", "free_disk_gb": round(disk, 2),
                 "available_ram_gb": round(ram, 2)})
            return 2
        cmd = [sys.executable, "-m", "rl.train_sim", "--kind", "routing", "--seed", str(seed),
               "--timesteps", "300000", "--vec", "dummy", "--output", out.relative_to(REPO).as_posix()]
        log({"seed": seed, "status": "started", "cmd": cmd[1:], "free_disk_gb": round(disk, 2),
             "available_ram_gb": round(ram, 2)})
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=REPO)
        log({"seed": seed, "status": "complete" if rc == 0 and out.exists() else "failed", "returncode": rc,
             "wall_s": round(time.time() - t0, 1)})
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
