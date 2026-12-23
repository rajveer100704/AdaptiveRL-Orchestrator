"""Episode instrumentation for the fallback-ranking follow-up: topology snapshots, intended capacity
actions, action replay and per-episode sidecars.

Registration: ``docs/fallback_ranking_followup_registration.yaml`` (``capacity_designs``,
``analysis.manipulation_checks.topology_agreement``, ``instrumentation``). No simulator change:
``ClusterSimulator.step_tick`` calls ``scaler.decide(sim, t)`` exactly at the registered snapshot
point (after ``_apply_failures`` and ``_lifecycle``, before capacity actions are applied) on every
decision tick (``t < duration_s`` and ``t % decision_interval_s == 0``), so everything is done by
scaler wrappers that only *read* simulator state:

* ``RecordingScaler(inner)`` records the count-level topology snapshot, an identity-level hash, the
  realized spawn/termination counters of the previous decision tick and the intended actions
  returned by ``inner``; it returns those actions unchanged and draws nothing.
* ``ReplayScaler(ticks, actions)`` returns recorded intended actions per decision tick (stateless).

Count-level snapshot (int16, 19 columns): for each pool in (cpu, gpu, quantized) the number of
workers PROVISIONING, WARMING, ACTIVE and healthy, ACTIVE and not healthy (stalled), DRAINING and
FAILED but still visible to the control plane (crash not yet detected, ``visible_active``); then
the 3-bit eligible-pool mask. TERMINATED workers and FAILED workers that are no longer visible are
excluded. The identity hash is the first 8 bytes (big-endian uint64) of the sha256 of the sorted
(pool, worker id, state, healthy, visible) tuples of the same workers.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from rl.cluster_sim import ACTIVE, DRAINING, FAILED, PROVISIONING, TERMINATED, WARMING, ClusterSimulator, SimResult
from rl.scenarios import POOLS

SNAPSHOT_STATES = ("provisioning", "warming", "active_healthy", "active_stalled", "draining", "failed_visible")
SNAPSHOT_COLUMNS = tuple(f"{p}_{s}" for p in POOLS for s in SNAPSHOT_STATES) + ("eligible_mask",)
N_SNAPSHOT_COLUMNS = len(SNAPSHOT_COLUMNS)  # 19
REALIZED_COLUMNS = ("spawns", "terminations", "spawns_blocked")
SIDECAR_FORMAT = "fallback-followup-sidecar-v1"

ACTION_DTYPE = np.dtype([("tick", "<i4"), ("actions", "i1", (len(POOLS),))])


def action_sequence_sha256(ticks: np.ndarray, actions: np.ndarray) -> str:
    """sha256 over the canonical encoding (int32 LE tick, 3 x int8 action) of every decision tick."""
    rows = np.empty(len(ticks), dtype=ACTION_DTYPE)
    rows["tick"] = np.asarray(ticks, dtype=np.int64)
    rows["actions"] = np.asarray(actions, dtype=np.int64).reshape(len(ticks), len(POOLS))
    return hashlib.sha256(rows.tobytes()).hexdigest()


def topology_snapshot(sim: ClusterSimulator, now: float) -> tuple[np.ndarray, int]:
    """(count-level snapshot int16[19], identity-level uint64 hash) at time ``now``; read-only."""
    visible = {id(w) for p in range(len(POOLS)) for w in sim.visible_active(p, now)}
    counts = np.zeros((len(POOLS), len(SNAPSHOT_STATES)), dtype=np.int16)
    ident: list[tuple[int, str, str, bool, bool]] = []
    for w in sim.workers:
        if w.state == TERMINATED:
            continue
        vis = id(w) in visible
        if w.state == FAILED and not vis:
            continue
        healthy = bool(sim.healthy(w, now))
        if w.state == PROVISIONING:
            col = 0
        elif w.state == WARMING:
            col = 1
        elif w.state == ACTIVE:
            col = 2 if healthy else 3
        elif w.state == DRAINING:
            col = 4
        else:  # FAILED, crash not yet detected
            col = 5
        counts[w.pool, col] += 1
        ident.append((int(w.pool), str(w.wid), str(w.state), healthy, vis))
    mask = 0
    for p in sim.eligible_pools(now):
        mask |= 1 << int(p)
    snap = np.concatenate([counts.reshape(-1), np.array([mask], dtype=np.int16)])
    digest = hashlib.sha256(json.dumps(sorted(ident), separators=(",", ":")).encode()).digest()
    return snap, int.from_bytes(digest[:8], "big")


class RecordingScaler:
    """Wraps a scaler: records snapshots and intended actions at every decision tick."""

    def __init__(self, inner: Any, snapshot: bool = True):
        self.inner = inner
        self.name = getattr(inner, "name", type(inner).__name__)
        self.snapshot = bool(snapshot)
        self._clear()

    def _clear(self) -> None:
        self.ticks: list[int] = []
        self.actions: list[list[int]] = []
        self.snapshots: list[np.ndarray] = []
        self.identity: list[int] = []
        self._counter_marks: list[tuple[int, int, int]] = []

    def reset(self, rng: np.random.Generator) -> None:
        self._clear()
        self.inner.reset(rng)

    def decide(self, sim: ClusterSimulator, now: float) -> list[int]:
        c = sim.counters
        self._counter_marks.append((int(c["spawns"]), int(c["terminations"]), int(c["spawns_blocked"])))
        if self.snapshot:
            snap, ident = topology_snapshot(sim, now)
            self.snapshots.append(snap)
            self.identity.append(ident)
        actions = [int(a) for a in self.inner.decide(sim, now)]
        self.ticks.append(int(now))
        self.actions.append(actions)
        return actions

    def arrays(self, res: SimResult) -> dict[str, np.ndarray]:
        n = len(self.ticks)
        ticks = np.asarray(self.ticks, dtype=np.int32)
        actions = np.asarray(self.actions, dtype=np.int8).reshape(n, len(POOLS))
        # realized spawns / terminations / blocked spawns of each decision tick's actions: counter
        # differences between consecutive decision ticks (only apply_capacity_actions changes them)
        marks = np.asarray(self._counter_marks + [(int(res.counters["spawns"]), int(res.counters["terminations"]),
                                                   int(res.counters["spawns_blocked"]))], dtype=np.int64)
        realized = np.diff(marks, axis=0).astype(np.int16) if n else np.zeros((0, 3), dtype=np.int16)
        snaps = (np.vstack(self.snapshots).astype(np.int16) if self.snapshots
                 else np.zeros((0, N_SNAPSHOT_COLUMNS), dtype=np.int16))
        return {"action_ticks": ticks, "actions": actions, "realized": realized,
                "snapshots": snaps, "snapshot_identity": np.asarray(self.identity, dtype=np.uint64)}


class ReplayScaler:
    """Returns the recorded intended actions of a source episode for each decision tick."""

    name = "replay"

    def __init__(self, ticks: np.ndarray, actions: np.ndarray):
        acts = np.asarray(actions, dtype=np.int64).reshape(len(ticks), len(POOLS))
        self.by_tick = {int(t): [int(a) for a in row] for t, row in zip(np.asarray(ticks), acts, strict=True)}

    def reset(self, rng: np.random.Generator) -> None:
        pass

    def decide(self, sim: ClusterSimulator, now: float) -> list[int]:
        t = int(now)
        if t not in self.by_tick:
            raise ValueError(f"replay source has no recorded actions for decision tick {t}")
        return list(self.by_tick[t])


# --------------------------------------------------------------------------- per-episode summary
def empty_pool_ticks(ticks: np.ndarray, snapshots: np.ndarray) -> list[list[int]]:
    """[tick, pool] where the snapshot shows no PROVISIONING/WARMING/ACTIVE/DRAINING/visible FAILED worker."""
    out: list[list[int]] = []
    if not len(snapshots):
        return out
    per_pool = snapshots[:, : len(POOLS) * len(SNAPSHOT_STATES)].reshape(len(snapshots), len(POOLS), -1).sum(axis=2)
    for i, p in zip(*np.nonzero(per_pool == 0), strict=True):
        out.append([int(ticks[i]), int(p)])
    return out


def first_decision_tick_at_or_after(t: float, decision_interval: int) -> int:
    k = int(np.ceil(float(t) / decision_interval))
    return k * decision_interval


def replay_comparison(arrays: dict[str, np.ndarray], src: dict[str, Any], arrival_s: np.ndarray,
                      decision_interval: int, duration: int) -> dict[str, Any]:
    """Divergence and topology agreement of a replay episode against its source (both instrumented)."""
    fin, sfin = arrays["final_pool"], np.asarray(src["final_pool"])
    if fin.shape != sfin.shape:
        raise ValueError("replay and source episodes have different request counts")
    diff = np.nonzero(fin != sfin)[0]
    expected_ticks = [int(t) for t in range(0, duration, decision_interval)]
    out: dict[str, Any] = {"n_requests_with_different_final_pool": int(len(diff))}
    if len(diff):
        r = int(diff[0])
        out["first_divergence_request"] = r
        out["first_divergence_tick"] = first_decision_tick_at_or_after(float(arrival_s[r]), decision_interval)
    else:
        out["first_divergence_request"] = None
        out["first_divergence_tick"] = None

    def by_tick(ticks: np.ndarray, values: np.ndarray) -> dict[int, Any]:
        return {int(t): v for t, v in zip(ticks, values, strict=True)}

    rep_s = by_tick(arrays["action_ticks"], arrays["snapshots"])
    src_s = by_tick(np.asarray(src["action_ticks"]), np.asarray(src["snapshots"]))
    rep_i = by_tick(arrays["action_ticks"], arrays["snapshot_identity"])
    src_i = by_tick(np.asarray(src["action_ticks"]), np.asarray(src["snapshot_identity"]))
    agree = np.array([t in rep_s and t in src_s and np.array_equal(rep_s[t], src_s[t]) for t in expected_ticks])
    agree_id = np.array([t in rep_i and t in src_i and int(rep_i[t]) == int(src_i[t]) for t in expected_ticks])
    missing = int(sum(1 for t in expected_ticks if t not in rep_s or t not in src_s))
    out["n_expected_snapshots"] = int(len(expected_ticks))
    out["n_missing_snapshots"] = missing  # counted as disagreement (never dropped)
    out["topology_agreement_whole_episode"] = float(100.0 * agree.mean()) if len(agree) else None
    out["identity_agreement_whole_episode"] = float(100.0 * agree_id.mean()) if len(agree_id) else None
    t_div = out["first_divergence_tick"]
    if t_div is None or t_div >= duration:
        out["topology_agreement_post_divergence"] = 100.0
        out["no_divergence"] = True
    else:
        sel = np.asarray(expected_ticks) >= t_div
        out["topology_agreement_post_divergence"] = float(100.0 * agree[sel].mean())
        out["no_divergence"] = False
    rep_empty = {tuple(x) for x in empty_pool_ticks(arrays["action_ticks"], arrays["snapshots"])}
    src_empty = {tuple(x) for x in empty_pool_ticks(np.asarray(src["action_ticks"]), np.asarray(src["snapshots"]))}
    out["replay_only_empty_pool_ticks"] = [list(x) for x in sorted(rep_empty - src_empty)]
    return out


def build_episode_instrumentation(res: SimResult, router: Any, scaler: RecordingScaler,
                                  decision_interval: int, duration: int,
                                  replay_source: dict[str, Any] | None = None
                                  ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """JSON-safe instrumentation summary and the sidecar arrays of one finished episode."""
    arrays: dict[str, np.ndarray] = {"final_pool": np.asarray(res.pool, dtype=np.int8)}
    info: dict[str, Any] = {"sidecar_format": SIDECAR_FORMAT}
    episode_log = getattr(router, "episode_log", None)
    if episode_log is not None:
        log, rarr = episode_log(res)
        info.update(log)
        arrays.update(rarr)
    else:
        info["router"] = getattr(router, "name", type(router).__name__)
    sarr = scaler.arrays(res)
    arrays.update(sarr)
    info["action_sequence_sha256"] = action_sequence_sha256(sarr["action_ticks"], sarr["actions"])
    info["n_snapshots"] = int(len(sarr["snapshots"]))
    info["n_decision_ticks"] = int(len(sarr["action_ticks"]))
    expected = np.arange(0, duration, decision_interval, dtype=np.int32)
    info["snapshot_ticks_complete"] = bool(np.array_equal(sarr["action_ticks"], expected)
                                           and len(sarr["snapshots"]) == len(expected))
    info["empty_pool_ticks"] = empty_pool_ticks(sarr["action_ticks"], sarr["snapshots"])
    info["realized_totals"] = {k: int(sarr["realized"][:, i].sum()) for i, k in enumerate(REALIZED_COLUMNS)}
    if replay_source is not None:
        info["replay"] = {"source_key": replay_source["source_key"],
                          "source_action_sha256": replay_source["action_sha256"],
                          "actions_match_source": info["action_sequence_sha256"] == replay_source["action_sha256"],
                          **replay_comparison(arrays, replay_source, np.asarray(res.arrival_s), decision_interval,
                                              duration)}
        src_real = replay_source.get("realized")
        if src_real is not None and len(src_real) == len(sarr["realized"]):
            same = np.all(np.asarray(src_real) == sarr["realized"], axis=1)
            info["replay"]["action_realization_agreement"] = float(100.0 * same.mean()) if len(same) else None
    return info, arrays


# --------------------------------------------------------------------------- sidecar files
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sidecar(directory: Path, episode_key: str, arrays: dict[str, np.ndarray],
                  repo_root: Path | None = None) -> dict[str, Any]:
    """Write ``<directory>/<episode_key>.npz`` (never overwrites: a suffix is added if it exists)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{episode_key}.npz"
    n = 1
    while path.exists():
        path = directory / f"{episode_key}.{n}.npz"
        n += 1
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        payload: dict[str, Any] = {"format": np.array(SIDECAR_FORMAT), **arrays}
        np.savez_compressed(f, **payload)
    os.replace(tmp, path)
    shown = path
    if repo_root is not None:
        try:
            shown = path.resolve().relative_to(Path(repo_root).resolve())
        except ValueError:
            shown = path.resolve()
    return {"path": shown.as_posix(), "sha256": _sha256_file(path), "bytes": path.stat().st_size}


def load_sidecar(ref: dict[str, Any], repo_root: Path) -> dict[str, np.ndarray]:
    """Load a sidecar after verifying its sha256 against the record's reference."""
    p = Path(ref["path"])
    path = p if p.is_absolute() else Path(repo_root) / p
    if not path.exists():
        raise FileNotFoundError(f"sidecar not found: {path}")
    digest = _sha256_file(path)
    if digest != ref["sha256"]:
        raise ValueError(f"sidecar sha256 mismatch for {path}: {digest} != {ref['sha256']}")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
