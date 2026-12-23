import asyncio
import json
import os

from broker.redis_manager import redis_manager
from rl.capacity_feature_extractor import capacity_feature_extractor
from shared.logging import setup_logging

logger = setup_logging()


class AutoscalerDaemon:
    """Periodically maps queue/registry/heartbeat state to PPO capacity actions.

    Actions are pushed to the ``scaling_commands`` Redis list consumed by
    ``workers/worker_pool_manager.py``. Encoding per pool: 0=terminate, 1=no-op, 2=spawn
    (same as rl/capacity_environment.py).
    """

    def __init__(self, model_path="models/ppo_capacity_v1.zip", interval_s: float = 5.0):
        self.model_path = model_path
        self.model = None
        self.interval_s = interval_s
        self.pools = ["cpu", "gpu", "quantized"]

        if os.path.exists(self.model_path):
            from stable_baselines3 import PPO

            self.model = PPO.load(self.model_path, device="cpu")
            logger.info("capacity_model_loaded", path=self.model_path)
        else:
            logger.warning("capacity_model_missing", path=self.model_path)

    async def decide(self):
        queue_depths = {}
        for pool in self.pools:
            queue_depths[f"queue_{pool}"] = await redis_manager.get_queue_depth(f"queue_{pool}")

        registry = await redis_manager.get_worker_registry()
        heartbeats = await redis_manager.get_worker_heartbeats()
        state = capacity_feature_extractor.extract(queue_depths, registry, heartbeats)

        if self.model is None:
            return []
        action, _ = self.model.predict(state, deterministic=True)
        action = action[0]  # predict returns a batch
        commands = []
        for idx, p_action in enumerate(action):
            pool = self.pools[idx]
            if p_action == 2:
                commands.append({"pool": pool, "action": "SPAWN"})
            elif p_action == 0:
                commands.append({"pool": pool, "action": "TERMINATE"})
        for cmd in commands:
            logger.info("scaling_decision", pool=cmd["pool"], action=cmd["action"])
            await redis_manager.redis.rpush("scaling_commands", json.dumps(cmd))
        return commands

    async def run(self):
        from shared.tracing import get_tracer

        tracer = get_tracer("autoscaler")
        logger.info("autoscaler_daemon_started")

        while True:
            with tracer.start_as_current_span("autoscaler.cycle"):
                try:
                    await self.decide()
                except Exception as e:
                    logger.error("autoscaler_error", error=str(e))

            await asyncio.sleep(self.interval_s)  # evaluate every 5 seconds


if __name__ == "__main__":
    daemon = AutoscalerDaemon()
    asyncio.run(daemon.run())
