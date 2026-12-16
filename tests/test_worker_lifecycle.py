"""Worker lifecycle: schema states and the simulator's state machine."""

from rl.cluster_sim import ACT_NOOP, ACT_SPAWN, ACT_TERMINATE, ACTIVE, PROVISIONING, TERMINATED, WARMING, ClusterSimulator
from rl.policies import LeastLoadedRouter
from rl.scenarios import generate_trace, load_scenario
from shared.schemas import WorkerHeartbeat, WorkerState


class Script:
    name = "script"

    def __init__(self, s):
        self.s = s

    def reset(self, rng):
        pass

    def decide(self, sim, now):
        return self.s.get(int(now), [ACT_NOOP] * 3)


def test_worker_state_transitions():
    states = [s.name for s in WorkerState]
    for s in ("PROVISIONING", "WARMING", "ACTIVE", "DRAINING", "TERMINATED"):
        assert s in states
    cfg = load_scenario("reference_lifecycle", {"duration_s": 200, "warmup_s": 0, "workload": {"base_rate": 0.0}})
    sim = ClusterSimulator(generate_trace(cfg, 0), LeastLoadedRouter(),
                           Script({0: [ACT_SPAWN, ACT_NOOP, ACT_NOOP], 100: [ACT_TERMINATE, ACT_NOOP, ACT_NOOP]}))
    seen = []
    for t in range(150):
        sim.step_tick(t)
        w = sim.workers[-1]
        if not seen or seen[-1] != w.state:
            seen.append(w.state)
    # new worker: PROVISIONING -> WARMING -> ACTIVE; terminate drains the newest idle worker
    assert seen[:3] == [PROVISIONING, WARMING, ACTIVE]
    assert seen[-1] == TERMINATED
    assert WARMING in seen


def test_heartbeat_freshness():
    hb = WorkerHeartbeat(worker_id="w1", status="healthy", state=WorkerState.ACTIVE, active_requests=0,
                         max_concurrency=10, avg_latency_ms=150.0)
    assert hb.worker_id == "w1"
    assert hb.state == WorkerState.ACTIVE
    assert hb.model_dump(mode="json")["timestamp"].endswith("+00:00") or "Z" in hb.model_dump(mode="json")["timestamp"]


def test_scaling_hysteresis_logic():
    cfg = load_scenario("reference_lifecycle", {"duration_s": 120, "warmup_s": 0, "workload": {"base_rate": 0.0}})
    sim = ClusterSimulator(generate_trace(cfg, 0), LeastLoadedRouter(),
                           Script({t: [ACT_SPAWN, ACT_NOOP, ACT_NOOP] for t in range(0, 25)}))
    for t in range(30):
        sim.step_tick(t)
    assert sim.counters["spawns"] == 1  # 30 s cooldown blocks the other 24 attempts
    assert sim.counters["spawns_blocked"] == 24
