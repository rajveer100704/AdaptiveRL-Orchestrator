"""Train the PPO routing policy on rl/environment.py (routing-v1.1).

Example::

    python -m rl.train --seed 0 --timesteps 50000 --output models/ppo_routing_seed0.zip

The pretrained ``models/ppo_v2.zip`` is never overwritten unless ``--force`` is given.
"""

from rl.training_utils import check_output, training_parser, write_sidecar


def train(argv=None):
    args = training_parser(__doc__, "models/ppo_routing_candidate.zip", 50000).parse_args(argv)
    out = check_output(args.output, args.force)
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    from rl.environment import ENV_VERSION, InferenceSimulationEnv

    env = make_vec_env(lambda: InferenceSimulationEnv(max_steps=2000), n_envs=4, seed=args.seed)
    print(f"Training PPO routing policy on {ENV_VERSION} (seed={args.seed}, timesteps={args.timesteps})...")
    model = PPO("MlpPolicy", env, verbose=1, seed=args.seed, device="cpu")
    model.learn(total_timesteps=args.timesteps)
    model.save(str(out))
    write_sidecar(out, {"training_seed": args.seed, "env_version": ENV_VERSION, "total_timesteps": args.timesteps,
                        "algorithm": "PPO", "hyperparameters": "stable-baselines3 defaults, n_envs=4"})
    print(f"Training complete. Model saved to {out}")


if __name__ == "__main__":
    train()
