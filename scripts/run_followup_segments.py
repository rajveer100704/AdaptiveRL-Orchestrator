"""Segmented execution of a fallback-ranking follow-up experiment (G3 and the other phases).

Registration ``execution.segmentation``: one segment per (checkpoint, capacity design), each its own
``run_id`` and run-start provenance. Order: H_LL first; then per checkpoint in seed order: static,
threshold, replay (natural-threshold action replay and self-replay); anything else last. Resume relies
on episode keys: a segment whose episodes all have successful records is skipped.

Registered safeguards (``execution.safeguards``) checked before every segment: >= 3.0 GB free disk on
the results root's drive, >= 1.5 GB available RAM, and no other evaluation or training process. Inside
a segment the runner stops at a record boundary below 1.5 GB free disk and on a G3 structural
violation. Nothing is ever deleted to make room. Usage::

    .venv/Scripts/python scripts/run_followup_segments.py --config configs/experiments/fallback_followup_holdout.yaml \
        [--results-root benchmarks/results/followup] [--wait-minutes 0] [--dry-run]

Exit codes: 0 all segments complete (and aggregated); 1 error episodes or incomplete segment;
2 start guard failed (or disk guard stop inside a segment); 3 structural violation.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MIN_START_DISK_GB = 3.0
MIN_START_RAM_GB = 1.5
POLL_S = 60
OTHER_PROCESS_PATTERNS = ("rl.train_sim", "evaluation run", "train_followup_checkpoints", "run_followup_segments")
CAPACITY_ORDER = ("static", "threshold", "replay")
EXIT_CODES = {"stopped_disk_guard": 2, "stopped_structural_violation": 3}


# --------------------------------------------------------------------------- segment plan (pure)
def is_hll(name: str, spec: dict[str, Any]) -> bool:
    groups = [str(g).lower() for g in spec.get("groups") or []]
    return spec.get("router") == "least_loaded" or "hll" in name.lower() or any(
        g in ("hll", "h_ll") for g in groups)


def checkpoint_seed(name: str, spec: dict[str, Any], checkpoints: dict[str, str]) -> int | None:
    """Training seed of a strategy's routing checkpoint: group ``sNN``, else name prefix ``sNN_``,
    else the routing checkpoint's entry name or file name (``..._sNN`` / ``..._sNN.zip``)."""
    for g in spec.get("groups") or []:
        m = re.fullmatch(r"s(\d+)", str(g))
        if m:
            return int(m.group(1))
    m = re.match(r"s(\d+)_", name)
    if m:
        return int(m.group(1))
    ck = str(spec.get("routing_checkpoint", "routing"))
    for text in (ck, Path(str(checkpoints.get(ck, ""))).stem):
        m = re.search(r"_s(\d+)$", text)
        if m:
            return int(m.group(1))
    return None


def capacity_design(spec: dict[str, Any]) -> str:
    return "replay" if spec.get("scaler") == "replay" else str(spec.get("scaler"))


def build_segments(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Ordered segments ``{"name", "checkpoint_seed", "capacity", "strategies"}`` of a config dict.

    Strategies keep their config order inside a segment. Unclassified strategies (no checkpoint seed)
    form trailing segments per capacity design.
    """
    strategies: dict[str, dict[str, Any]] = raw["strategies"]
    checkpoints = dict(raw.get("checkpoints") or {})
    hll = [n for n, s in strategies.items() if is_hll(n, s)]
    groups: dict[tuple[int | None, str], list[str]] = {}
    for name, spec in strategies.items():
        if name in hll:
            continue
        groups.setdefault((checkpoint_seed(name, spec, checkpoints), capacity_design(spec)), []).append(name)

    def order(k: tuple[int | None, str]) -> tuple[int, int, int, str]:
        seed, cap = k
        cap_rank = CAPACITY_ORDER.index(cap) if cap in CAPACITY_ORDER else len(CAPACITY_ORDER)
        return (1 if seed is None else 0, seed or 0, cap_rank, cap)

    out: list[dict[str, Any]] = []
    if hll:
        out.append({"name": "hll", "checkpoint_seed": None, "capacity": "mixed", "strategies": hll})
    for seed, cap in sorted(groups, key=order):
        name = f"s{seed}_{cap}" if seed is not None else f"other_{cap}"
        out.append({"name": name, "checkpoint_seed": seed, "capacity": cap, "strategies": groups[(seed, cap)]})
    return out


# --------------------------------------------------------------------------- start guards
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


def list_processes() -> list[dict[str, Any]]:
    """``[{"pid", "ppid", "cmd"}]`` of all processes (PowerShell CIM on Windows, /proc elsewhere)."""
    if sys.platform == "win32":
        ps = ("Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,CommandLine "
              "| ConvertTo-Json -Compress")
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                             capture_output=True, text=True, timeout=120, check=True).stdout
        rows = json.loads(out or "[]")
        rows = rows if isinstance(rows, list) else [rows]
        return [{"pid": int(r["ProcessId"]), "ppid": int(r.get("ParentProcessId") or 0),
                 "cmd": r.get("CommandLine") or ""} for r in rows]
    procs = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        procs.append({"pid": int(d.name), "ppid": ppid, "cmd": cmd})
    return procs


def is_python(cmd: str) -> bool:
    """True if the command line's executable is a Python interpreter (shell wrappers that merely
    mention a pattern in their ``-c`` string are not evaluation or training processes)."""
    cmd = cmd.strip()
    exe = cmd[1:].split('"', 1)[0] if cmd.startswith('"') else cmd.split(" ", 1)[0]
    return re.sub(r"\.exe$", "", Path(exe.replace("\\", "/")).name.lower()).startswith("python")


def other_processes(procs: list[dict[str, Any]], own_pid: int) -> list[dict[str, Any]]:
    """Python evaluation/training processes other than this one and its ancestors."""
    parent = {p["pid"]: p["ppid"] for p in procs}
    exclude = set()
    pid = own_pid
    while pid and pid not in exclude:
        exclude.add(pid)
        pid = parent.get(pid, 0)
    return [p for p in procs if p["pid"] not in exclude and is_python(p["cmd"])
            and any(pat in p["cmd"] for pat in OTHER_PROCESS_PATTERNS)]


def start_guards(results_root: Path) -> dict[str, Any]:
    probe = results_root if results_root.exists() else REPO
    disk = shutil.disk_usage(probe).free / 1024**3
    ram = available_ram_gb()
    others = other_processes(list_processes(), os.getpid())
    failed = []
    if disk < MIN_START_DISK_GB:
        failed.append("free_disk")
    if ram < MIN_START_RAM_GB:
        failed.append("available_ram")
    if others:
        failed.append("other_process")
    return {"ok": not failed, "failed": failed, "free_disk_gb": round(disk, 2), "available_ram_gb": round(ram, 2),
            "other_processes": [{"pid": p["pid"], "cmd": p["cmd"][:200]} for p in others]}


# --------------------------------------------------------------------------- execution
def segment_keys(seg: dict[str, Any], plan_keys: dict[tuple[str, int, str], str]) -> set[str]:
    names = set(seg["strategies"])
    return {k for (_scen, _seed, sname), k in plan_keys.items() if sname in names}


def ok_keys(episodes_path: Path) -> set[str]:
    from evaluation.runner import read_records

    return {r["episode_key"] for r in read_records(episodes_path) if r.get("status") == "ok"}


def log_segment(path: Path, entry: dict[str, Any]) -> None:
    entry = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **entry}
    print(json.dumps(entry, default=str), flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def wait_for_guards(results_root: Path, wait_minutes: float) -> dict[str, Any]:
    deadline = time.time() + wait_minutes * 60
    while True:
        g = start_guards(results_root)
        if g["ok"] or time.time() + POLL_S > deadline:
            return g
        print(f"start guards not met ({', '.join(g['failed'])}); retrying in {POLL_S} s", flush=True)
        time.sleep(POLL_S)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--results-root", default="benchmarks/results/followup")
    ap.add_argument("--wait-minutes", type=float, default=0.0,
                    help="poll the start guards every 60 s for up to this long (0: stop at once, exit 2)")
    ap.add_argument("--dry-run", action="store_true", help="print the segments with episode counts; run nothing")
    ap.add_argument("--no-structural-stop", action="store_true",
                    help="disable the G3 structural stop (registered for the holdout only; used for D11)")
    args = ap.parse_args(argv)

    from evaluation.runner import experiment_dirs, load_experiment, plan_experiment, run_experiment

    root = Path(args.results_root)
    root = root if root.is_absolute() else REPO / root
    exp = load_experiment(args.config)
    plan = plan_experiment(exp)
    segments = build_segments(exp.raw)
    episodes_path = experiment_dirs(exp.name, root)["raw"] / "episodes.jsonl"
    seg_log = experiment_dirs(exp.name, root)["raw"] / "segments.jsonl"
    done_keys = ok_keys(episodes_path)

    if args.dry_run:
        total = 0
        for i, seg in enumerate(segments, 1):
            keys = segment_keys(seg, plan["keys"])
            total += len(keys)
            print(f"{i:3d}. {seg['name']:<22} episodes={len(keys):5d} done={len(keys & done_keys):5d} "
                  f"strategies={','.join(seg['strategies'])}")
        print(f"{len(segments)} segments, {total} episodes (plan {len(plan['keys'])}); results root {root}")
        return 0 if total == len(plan["keys"]) else 1

    for i, seg in enumerate(segments, 1):
        keys = segment_keys(seg, plan["keys"])
        done_keys = ok_keys(episodes_path)
        base = {"experiment": exp.name, "segment": seg["name"], "index": i, "of": len(segments),
                "strategies": seg["strategies"], "episodes": len(keys)}
        if keys <= done_keys:
            log_segment(seg_log, {**base, "event": "segment_skipped_complete"})
            continue
        guards = wait_for_guards(root, args.wait_minutes)
        if not guards["ok"]:
            log_segment(seg_log, {**base, "event": "segment_blocked_by_start_guard", "guards": guards})
            return 2
        log_segment(seg_log, {**base, "event": "segment_start", "episodes_done_before": len(keys & done_keys),
                              "guards": guards})
        t0 = time.time()
        try:
            res = run_experiment(args.config, workers=1, results_root=root, only_strategies=seg["strategies"],
                                 structural_stop=not args.no_structural_stop)
        except Exception as exc:
            log_segment(seg_log, {**base, "event": "segment_end", "status": "exception",
                                  "error": f"{type(exc).__name__}: {exc}", "wall_s": round(time.time() - t0, 1)})
            raise
        end = {**base, "event": "segment_end", "run_id": res["run_id"], "status": res["status"], "ok": res["ok"],
               "errors": res["errors"], "reused": res["reused"], "complete": res["complete"],
               "wall_s": round(time.time() - t0, 1)}
        if res["structural_violations"]:
            end["structural_violation_keys"] = [v["episode_key"] for v in res["structural_violations"]]
        log_segment(seg_log, end)
        if res["stopped"]:
            return EXIT_CODES.get(res["status"], 2)
        if res["errors"] or not res["complete"]:
            return 1

    from evaluation.aggregate import aggregate_experiment

    aggregate_experiment(args.config, results_root=root)
    log_segment(seg_log, {"experiment": exp.name, "event": "aggregated", "segments": len(segments)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
