#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_DIR:?Set MODEL_DIR to the complete Qwen3.5-9B directory}"
IMAGE=${IMAGE:-nvcr.m.daocloud.io/nvidia/vllm:26.03-py3}
RUN_ROOT=${RUN_ROOT:-$PWD/private/week1}
CODE_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
for tag in day03-l2048-u0.25-r{1,2} day03-l8192-u0.25-r{1,2} day03-l8192-u0.35-r{1,2}; do
    if [ -e "$RUN_ROOT/$tag" ]; then
        echo "Refusing to overwrite $RUN_ROOT/$tag; choose a fresh RUN_ROOT." >&2
        exit 1
    fi
done
mkdir -p "$RUN_ROOT"
python3 "$CODE_DIR/verify.py" --model-dir "$MODEL_DIR" --image "$IMAGE" \
    --output "$RUN_ROOT/day03-provenance.json"
IMAGE=$(docker image inspect "$IMAGE" --format '{{.Id}}')
if [ "${1:-}" = --verify-only ]; then exit 0; fi
OWNER_TOKEN="t2t-cache-$$"
active_container=''
cleanup() {
    status=$?
    trap - EXIT INT TERM
    if [ -n "$active_container" ]; then
        owner=$(docker inspect "$active_container" --format '{{index .Config.Labels "org.tokens-to-torque.run"}}' 2>/dev/null || true)
        if [ "$owner" = "$OWNER_TOKEN" ]; then
            docker kill --signal=TERM "$active_container" >> "$RUN_ROOT/cleanup.log" 2>&1 || true
            for ((waited=0;waited<120;waited++)); do
                running=$(docker inspect "$active_container" --format '{{.State.Running}}' 2>/dev/null || true)
                [ "$running" != true ] && break
                sleep 1
            done
            if [ "${running:-}" = true ]; then
                echo "Graceful stop timed out; inspect $active_container before any further GPU work." >&2
                status=1
            fi
        fi
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for config in '2048 0.25' '8192 0.25' '8192 0.35'; do
    read -r maxlen util <<< "$config"
    for repeat in 1 2; do
        tag="day03-l${maxlen}-u${util}-r${repeat}"
        mkdir "$RUN_ROOT/$tag"
        nvidia-smi --query-compute-apps=pid,process_name --format=csv > "$RUN_ROOT/$tag/preflight.txt"
        [ "$(wc -l < "$RUN_ROOT/$tag/preflight.txt")" -le 1 ] || { echo 'GPU busy; aborting' >&2; exit 1; }
        active_container="t2t-cache-probe-$$"
        command=(docker run --rm --name "$active_container" --label "org.tokens-to-torque.run=$OWNER_TOKEN"
            --gpus all --ipc=host -v "$MODEL_DIR:/model:ro" -v "$CODE_DIR:/code:ro"
            -v "$RUN_ROOT:/runs" -w /code -e PYTHONPATH=/code
            -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 --entrypoint python3 "$IMAGE"
            /code/cache_probe.py --model /model --max-model-len "$maxlen"
            --gpu-memory-utilization "$util" --output "/runs/$tag/cache.json")
        printf '%q ' "${command[@]}" > "$RUN_ROOT/$tag/command.txt"
        printf '\n' >> "$RUN_ROOT/$tag/command.txt"
        sha256sum "$CODE_DIR/cache_probe.py" > "$RUN_ROOT/$tag/probe-source.sha256"
        date -u +%FT%TZ > "$RUN_ROOT/$tag/start.txt"
        timeout 900 "${command[@]}" > "$RUN_ROOT/$tag/run.log" 2>&1
        date -u +%FT%TZ > "$RUN_ROOT/$tag/end.txt"
        active_container=''
        echo "$tag complete"
    done
done
