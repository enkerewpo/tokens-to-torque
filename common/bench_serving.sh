#!/usr/bin/env bash
set -euo pipefail
NAME=${NAME:-t2t-week1}
RUN_ROOT=${RUN_ROOT:-$PWD/private}
TAG=${TAG:-bench}
CONCURRENCY=${CONCURRENCY:-4}
NUM_PROMPTS=${NUM_PROMPTS:-64}
INPUT_LEN=${INPUT_LEN:-256}
OUTPUT_LEN=${OUTPUT_LEN:-128}
REPEATS=${REPEATS:-3}
CODE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [ -e "$RUN_ROOT/$TAG" ]; then
    echo "Refusing to overwrite $RUN_ROOT/$TAG; choose a fresh TAG or RUN_ROOT." >&2
    exit 1
fi
mkdir -p "$RUN_ROOT/$TAG"
python3 "$CODE_DIR/serving_telemetry.py" --output "$RUN_ROOT/$TAG/temperature.csv" --seconds 3600 &
telemetry_pid=$!
active_lease=''
OWNER_TOKEN=$(python3 -c 'import uuid; print(uuid.uuid4().hex)')
cleanup() {
    status=$?
    trap - EXIT INT TERM
    if [ -n "$active_lease" ]; then
        if ! docker exec -i "$NAME" python3 - stop "$active_lease" "$OWNER_TOKEN" < "$CODE_DIR/container_bench.py" >> "$RUN_ROOT/$TAG/cleanup.log" 2>&1; then
            echo 'Client cleanup needs inspection; see cleanup.log and retained lease.' >&2
            status=1
        fi
    fi
    kill -TERM "$telemetry_pid" 2>/dev/null || true
    wait "$telemetry_pid" 2>/dev/null || true
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for ((repeat=1;repeat<=REPEATS;repeat++)); do
    command=(vllm bench serve --backend vllm
        --base-url http://localhost:8000 --endpoint /v1/completions
        --model Qwen/Qwen3.5-9B --tokenizer /model
        --dataset-name random --random-input-len "$INPUT_LEN"
        --random-output-len "$OUTPUT_LEN" --random-range-ratio 0
        --num-prompts "$NUM_PROMPTS" --max-concurrency "$CONCURRENCY"
        --request-rate inf --seed 42 --num-warmups 4 --ignore-eos
        --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99
        --save-result --save-detailed --result-dir "/runs/$TAG"
        --result-filename "repeat${repeat}.json" --disable-tqdm)
    printf '%q ' "${command[@]}" > "$RUN_ROOT/$TAG/repeat${repeat}.command"
    printf '\n' >> "$RUN_ROOT/$TAG/repeat${repeat}.command"
    curl -fsS http://localhost:8000/metrics > "$RUN_ROOT/$TAG/repeat${repeat}.before.prom"
    date -u +%FT%TZ > "$RUN_ROOT/$TAG/repeat${repeat}.start.txt"
    active_lease="/runs/$TAG/repeat${repeat}.lease.json"
    docker exec -i "$NAME" python3 - run "$active_lease" "$OWNER_TOKEN" 3600 "${command[@]}" \
        < "$CODE_DIR/container_bench.py" > "$RUN_ROOT/$TAG/repeat${repeat}.log" 2>&1
    active_lease=''
    date -u +%FT%TZ > "$RUN_ROOT/$TAG/repeat${repeat}.end.txt"
    curl -fsS http://localhost:8000/metrics > "$RUN_ROOT/$TAG/repeat${repeat}.after.prom"
    echo "$TAG repeat $repeat complete"
done
