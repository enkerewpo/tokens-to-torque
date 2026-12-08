#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
CONCURRENCY=$(python3 "$ROOT/days/day06_operating-point/code/select.py" \
    "$ROOT/days/day05_continuous-batching/results/results.csv")
NUM_PROMPTS=$(python3 "$ROOT/days/day06_operating-point/code/select.py" \
    "$ROOT/days/day05_continuous-batching/results/results.csv" --validation-prompts)
export CONCURRENCY NUM_PROMPTS
TAG="day06-c$CONCURRENCY" REPEATS=2 bash "$ROOT/common/bench_serving.sh"
