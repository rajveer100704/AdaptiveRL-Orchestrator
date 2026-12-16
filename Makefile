# POSIX make (Linux/macOS/Git Bash). On Windows PowerShell run the commands shown in the
# README directly - every target is a single `uv run ...` command and needs no PYTHONPATH.
.PHONY: setup test cov lint typecheck smoke experiment report regress train-routing train-capacity \
        compose-config run stop clean

PY := uv run python

setup:
	uv sync --python 3.11

test:
	uv run pytest -q

cov:
	uv run pytest -q --cov --cov-report=term --cov-report=html --cov-report=xml

lint:
	uv run ruff check .

typecheck:
	uv run mypy

# Deterministic low-cost experiment (2 scenarios x 2 seeds x 9 strategies), with report.
smoke:
	$(PY) -m evaluation all --config configs/experiments/smoke.yaml

# Full matrix (4 scenario families x 20 seeds x 9 strategies); resumable and cached.
experiment:
	$(PY) -m evaluation run --config configs/experiments/main.yaml

report:
	$(PY) -m evaluation report --config configs/experiments/main.yaml

# Example regression gate (dry run): candidate vs active capacity policy on identical traces.
regress:
	$(PY) -m rl.pipeline --kind capacity --active models/ppo_capacity_v1.zip --candidate models/ppo_capacity_v1.zip

# Training never overwrites the pretrained checkpoints (refuses unless --force).
train-routing:
	$(PY) -m rl.train --seed 0 --output models/ppo_routing_seed0.zip

train-capacity:
	$(PY) -m rl.train_capacity --seed 0 --output models/ppo_capacity_seed0.zip

compose-config:
	docker compose -f docker/docker-compose.yml config -q

run:
	docker compose -f docker/docker-compose.yml up -d --build
	@echo "Gateway http://localhost:8000 | Grafana http://localhost:3000 | Jaeger http://localhost:16686 | Prometheus http://localhost:9090"

stop:
	docker compose -f docker/docker-compose.yml down

# Removes caches and coverage output only. Never deletes checkpoints or experiment results.
clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage coverage.xml
