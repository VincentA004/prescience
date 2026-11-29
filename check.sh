#!/bin/sh
set -eu

cd "$(dirname "$0")/backend"
python="${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python"
if [ ! -x "$python" ]; then
  printf '%s\n' 'Run uv sync --locked --project backend from the repo root to set up the test environment.' >&2
  exit 1
fi

exec "$python" -m pytest -q \
  tests/test_actor_brain.py \
  tests/test_information_forecast.py \
  tests/test_fork_queue.py \
  tests/test_world.py \
  tests/test_world_forecast.py \
  tests/test_world_simulation.py::test_world_runner_audits_branch_and_scores_frozen_forecast \
  tests/test_world_simulation.py::test_failed_decision_can_resume_from_the_last_checkpoint
