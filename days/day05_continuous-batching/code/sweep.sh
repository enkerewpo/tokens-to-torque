#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
for c in 1 4 16 64; do
    TAG="day04-c$c" CONCURRENCY="$c" REPEATS=2 bash "$ROOT/common/bench_serving.sh"
done
