# Technical walkthrough

A guided reading of the code for a reviewer, in the order the system is built. Each section names the
files to open and the decision that matters. Results live in [../benchmark_report.md](../benchmark_report.md),
status in [implementation_status.md](implementation_status.md); neither is repeated here.

## 1. The problem being modelled

Heterogeneous pools (cpu: cheap and slow; gpu: fast, 10x the price; quantized: in between, with a
quality penalty) serve requests for models that must be in a worker's memory before use. Two
controllers act on it: a **router** per request and a **capacity controller** that spawns or drains
workers, where a spawn takes 30 s to provision plus 15 s to warm (longer and unreliable in the
delayed-provisioning family). Workers crash, stall and fail to provision. The questions are whether
learned (PPO) controllers handle this better than heuristics, and which layer matters.

## 2. One simulator, two consumers (`rl/cluster_sim.py`)

* The original repo had three inconsistent models: two Gym envs with different dynamics and a
  telemetry generator with hard-coded outcomes. Every reported number now comes from one
  request-level simulator.
* Decision: **request-level FIFO queues with continuous time inside 1 s control ticks**. Per-tick
  aggregate queues (as in the capacity env) cannot express timeouts, cache misses per request or
  head-of-line blocking; a full discrete-event engine was not needed for 1 s control.
* Decision: **heartbeat-delayed failure visibility**. A crashed worker is still routable until its
  heartbeat is 15 s old. Instant detection would understate the cost of failures for every policy.

## 3. Determinism as a data structure (`rl/scenarios.py`)

* A scenario YAML is deep-merged over `configs/scenarios/_base.yaml` and hashed.
* `generate_trace` produces everything random up front (arrivals, model ids, complexities, failure
  times, per-spawn provisioning outcomes) from four independent `SeedSequence` streams.
* Decision: **the trace is data, not a process**. Replaying the same trace for every strategy gives
  paired comparisons. Common random numbers for provisioning keep pairing intact even when strategies
  spawn different numbers of workers.

## 4. Policies behind one interface (`routing/policy_core.py`, `rl/policies.py`)

* Heuristics are pure functions over `PoolSnapshot`s, shared by the simulator and the live
  `routing/baselines.py`. The simulator and the live gateway run the same decision code.
* PPO checkpoints run through `NumpyMlpPolicy`: the SB3 MLP weights extracted into NumPy, verified
  bit-identical to `PPO.predict(deterministic=True)`. Evaluation does not depend on torch thread
  scheduling, and 720 episodes run in minutes on CPU.
* Observation builders reproduce the exact feature layout each checkpoint was trained on. The
  routing layout is asserted equal to the live `rl/feature_extractor.py`.

## 5. Experiments as cached, verifiable records (`evaluation/`)

* `runner.py`: each episode's identity is a hash of the code fingerprint, scenario hash, seed,
  strategy, checkpoint hashes and package versions. Records are appended to JSONL, and a re-run
  computes only missing or stale keys. Interrupting a run loses at most the in-flight tasks.
* `aggregate.py` refuses to silently mix stale records and checks that all strategies saw the same
  trace per (scenario, seed).
* `stats.py`: seeds are the replication unit; paired bootstrap, sign-flip permutation and Holm correction.
* `report.py` produces tables and figures, labelled "simulated" everywhere.

## 6. Safe promotion (`rl/pipeline.py`)

A candidate checkpoint is evaluated against the active one on identical traces across four
scenarios. Guardrails (p95 +10 %, p99 +15 %, success -0.5 pp, throughput -2 %, cost +10 %, failure
rate +0.5 pp, oscillations +2, recovery time +25 %) must all pass. Promotion verifies the candidate's
hash has not changed since evaluation and archives the active model to `models/archive/` for
rollback. Training scripts can no longer overwrite the shipped checkpoints.

## 7. The live path (`gateway/`, `broker/`, `workers/`, `scaling/`)

The Docker stack demonstrates the same policies behind a real HTTP and Redis Streams boundary,
with simulated worker execution. The fixes that made it able to serve traffic at all are listed in
[implementation_audit.md](implementation_audit.md) section 3. It was not exercised end-to-end in
this work (see the status page). Live measurements are kept separate from simulated ones by
`benchmarks/evaluate_temporal.py`.

## 8. What the evidence says about the original design claims

| original claim | what the evaluation shows |
|---|---|
| PPO routing learns locality preservation | `ppo_v2` routes ~all traffic to the GPU pool; cache-aware routing (a 3-line heuristic) is the best router |
| PPO capacity performs anticipatory pre-warming | it spawns from t=0 towards the per-pool maximum regardless of load; latency gains come with 7-74 % higher cost |
| hierarchical control beats heuristics | the hierarchical system's gains come from the capacity layer; the routing layer is overridden by fallbacks |
| regression pipeline rejects oscillating policies | the guardrail gate now exists and is tested; the old one compared a model with itself |
