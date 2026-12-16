"""Train the PPO capacity policy on rl/capacity_environment.py (capacity-v1.1).

Example::

    python -m rl.train_capacity --seed 0 --timesteps 30000 --output models/ppo_capacity_seed0.zip

The pretrained ``models/ppo_capacity_v1.zip`` is never overwritten unless ``--force`` is given.
"""

from rl.training_utils import check_output, training_parser, write_sidecar

HYPERPARAMS = dict(learning_rate=0.0003, n_steps=2048, batch_size=64, n_epochs=10, gamma=0.99,
                   gae_lambda=0.95, clip_range=0.2, ent_coef=0.01)


def train_capacity_model(argv=None):
    args = training_parser(__doc__, "models/ppo_capacity_candidate.zip", 30000).parse_args(argv)
    out = check_output(args.output, args.force)
    from stable_baselines3 import PPO

    from rl.capacity_environment import ENV_VERSION, CapacitySimulationEnv
    from shared.logging import setup_logging

    logger = setup_logging()
    env = CapacitySimulationEnv(max_steps=600)
    env.reset(seed=args.seed)
    logger.info("training_capacity_model", total_timesteps=args.timesteps, seed=args.seed, env_version=ENV_VERSION)
    model = PPO("MlpPolicy", env, verbose=1, seed=args.seed, device="cpu", **HYPERPARAMS)
    model.learn(total_timesteps=args.timesteps)
    model.save(str(out))
    write_sidecar(out, {"training_seed": args.seed, "env_version": ENV_VERSION, "total_timesteps": args.timesteps,
                        "algorithm": "PPO", "hyperparameters": HYPERPARAMS})
    logger.info("training_complete", path=str(out))


if __name__ == "__main__":
    train_capacity_model()
