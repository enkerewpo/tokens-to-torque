#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
TAG=${TAG:-day05-c4} CONCURRENCY=${CONCURRENCY:-4} REPEATS=3 bash "$ROOT/common/bench_serving.sh"
