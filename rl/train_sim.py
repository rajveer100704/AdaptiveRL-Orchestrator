"""Train candidate PPO policies on the evaluation simulator (rl/sim_env.py) or, as a budget
control, on the original capacity environment.

    python -m rl.train_sim --kind routing  --seed 11 --timesteps 300000 --output models/candidates/routing_sim_s11.zip
    python -m rl.train_sim --kind capacity --seed 21 --timesteps 100000 --output models/candidates/capacity_sim_s21.zip
    python -m rl.train_sim --kind capacity_v1env --seed 31 --timesteps 300000 --output models/candidates/capacity_v1env_s31.zip

Outputs next to the checkpoint: ``<name>.meta.json`` (seeds, env/observation version, reward
weights, hyperparameters, package versions, checkpoint sha256) and ``<name>.progress.csv`` (SB3
training log: episode reward, entropy loss, KL, explained variance per update). Existing files
are never overwritten unless --force. Training scenarios come from
``rl.sim_env.sample_training_scenario`` and never from the evaluation families.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

from rl.training_utils import check_output, write_sidecar

HYPERPARAMS = {
    "routing": dict(n_steps=1024, batch_size=512, n_epochs=10, learning_rate=3e-4, gamma=0.95, gae_lambda=0.95,
                    clip_range=0.2, ent_coef=0.01, vf_coef=0.5),
    "capacity": dict(n_steps=256, batch_size=256, n_epochs=10, learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
                     clip_range=0.2, ent_coef=0.01, vf_coef=0.5),
    # identical to rl/train_capacity.py (the original recipe); only the budget and seed change
    "capacity_v1env": dict(n_steps=2048, batch_size=64, n_epochs=10, learning_rate=3e-4, gamma=0.99,
                           gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.5),
}
N_ENVS = {"routing": 8, "capacity": 8, "capacity_v1env": 1}
REWARD = {
    "routing": {"lost_penalty": 6.0, "quality_weight": 2.0, "fallback_penalty": 0.5},
    "capacity": {"lost_weight": 0.05, "slo_weight": 0.01, "slo_s": 1.0, "decision_interval_s": 5},
}


def make_env_fn(kind: str):
    def fn():
        if kind == "routing":
            from rl.sim_env import ClusterRoutingEnv

            return ClusterRoutingEnv(**REWARD["routing"])
        if kind == "capacity":
            from rl.sim_env import ClusterCapacityEnv

            return ClusterCapacityEnv(**REWARD["capacity"])
        from rl.capacity_environment import CapacitySimulationEnv

        return CapacitySimulationEnv(max_steps=600)

    return fn


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=sorted(HYPERPARAMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--timesteps", type=int, required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--vec", choices=("subproc", "dummy"), default="subproc",
                    help="dummy: all envs in one process (same rollouts, less memory, slower)")
    args = ap.parse_args(argv)
    out = check_output(args.output, args.force)

    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    n_envs = N_ENVS[args.kind]
    vec_cls = SubprocVecEnv if (n_envs > 1 and args.vec == "subproc") else DummyVecEnv
    env = make_vec_env(make_env_fn(args.kind), n_envs=n_envs, seed=args.seed, vec_env_cls=vec_cls)
    hp = HYPERPARAMS[args.kind]
    model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0, **hp)
    logdir = Path(tempfile.mkdtemp(prefix="ppo_log_"))
    model.set_logger(configure(str(logdir), ["csv"]))
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps)
    wall = time.time() - t0
    model.save(str(out))
    env.close()
    progress = out.with_suffix(".progress.csv")
    shutil.copyfile(logdir / "progress.csv", progress)
    shutil.rmtree(logdir, ignore_errors=True)

    if args.kind == "capacity_v1env":
        from rl.capacity_environment import ENV_VERSION

        env_version, obs_v = ENV_VERSION, "v1"
    else:
        from rl.sim_env import OBS_VERSION, SIM_ENV_VERSION

        env_version, obs_v = SIM_ENV_VERSION, OBS_VERSION
    write_sidecar(out, {
        "training_seed": args.seed,
        "vec_env_seeds": [args.seed + i for i in range(n_envs)],
        "kind": args.kind,
        "env_version": env_version,
        "obs_version": obs_v,
        "training_scenarios": ("randomized generator rl.sim_env.sample_training_scenario (disjoint from "
                               "configs/scenarios evaluation families)" if args.kind != "capacity_v1env"
                               else "rl/capacity_environment.py fixed profile"),
        "reward": REWARD.get(args.kind, "rl/capacity_environment.py reward (unchanged)"),
        "total_timesteps": int(model.num_timesteps),
        "algorithm": "PPO (stable-baselines3 MlpPolicy, 64-64 tanh)",
        "hyperparameters": hp,
        "n_envs": n_envs,
        "vec_env": vec_cls.__name__,
        "wall_time_s": round(wall, 1),
        "progress_csv": progress.name,
    })
    print(json.dumps({"output": str(out), "timesteps": int(model.num_timesteps), "wall_time_s": round(wall, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
