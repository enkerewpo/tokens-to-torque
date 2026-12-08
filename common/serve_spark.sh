#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_DIR:?Set MODEL_DIR to the downloaded Qwen3.5-9B directory}"
IMAGE=${IMAGE:-nvcr.m.daocloud.io/nvidia/vllm:26.03-py3}
NAME=${NAME:-t2t-week1}
MAXLEN=${MAXLEN:-8192}
UTIL=${UTIL:-0.35}
RUN_DIR=${RUN_DIR:-$PWD/private/server}
RUN_ROOT=${RUN_ROOT:-$PWD/private}
if docker inspect "$NAME" >/dev/null 2>&1; then
    echo "Container $NAME already exists; inspect it before starting another service." >&2
    exit 1
fi
if [ -e "$RUN_DIR" ]; then
    echo "Refusing to overwrite $RUN_DIR; choose a fresh RUN_DIR." >&2
    exit 1
fi
mkdir -p "$RUN_DIR" "$RUN_ROOT"
nvidia-smi --query-compute-apps=pid,process_name --format=csv > "$RUN_DIR/preflight.txt"
if [ "$(wc -l < "$RUN_DIR/preflight.txt")" -gt 1 ]; then
    echo 'GPU has active compute processes; inspect before starting.' >&2
    exit 1
fi
printf '%s\n' "IMAGE=$IMAGE MAXLEN=$MAXLEN UTIL=$UTIL" > "$RUN_DIR/config.txt"
docker image inspect "$IMAGE" --format '{{.Id}} {{json .RepoDigests}}' >> "$RUN_DIR/config.txt"
OWNER_TOKEN=$(python3 -c 'import uuid; print(uuid.uuid4().hex)')
ready=false
cleanup() {
    status=$?
    trap - EXIT INT TERM
    if [ "$ready" != true ]; then
        owner=$(docker inspect "$NAME" --format '{{index .Config.Labels "org.tokens-to-torque.server"}}' 2>/dev/null || true)
        if [ "$owner" = "$OWNER_TOKEN" ]; then
            docker kill --signal=TERM "$NAME" >> "$RUN_DIR/cleanup.log" 2>&1 || true
            for ((waited=0; waited<120; waited++)); do
                running=$(docker inspect "$NAME" --format '{{.State.Running}}' 2>/dev/null || true)
                [ "$running" != true ] && break
                sleep 1
            done
            docker logs "$NAME" > "$RUN_DIR/server.log" 2>&1 || true
            if [ "${running:-}" = true ]; then
                echo "Graceful stop timed out; inspect $NAME before further GPU work." >&2
                status=1
            else
                docker rm "$NAME" >> "$RUN_DIR/cleanup.log" 2>&1 || true
            fi
        fi
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
docker run -d --name "$NAME" --label "org.tokens-to-torque.server=$OWNER_TOKEN" --gpus all --ipc=host --network host \
    -v "$RUN_ROOT:/runs" -v "$MODEL_DIR:/model:ro" -e HF_HUB_OFFLINE=1 \
    -e VLLM_NO_USAGE_STATS=1 --entrypoint vllm "$IMAGE" \
    serve /model --served-model-name Qwen/Qwen3.5-9B \
    --host localhost --port 8000 --dtype bfloat16 \
    --max-model-len "$MAXLEN" --gpu-memory-utilization "$UTIL" \
    --max-num-seqs 64 --max-num-batched-tokens 2048 --seed 42 \
    --enforce-eager --no-enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0}'
for ((i=0; i<180; i++)); do
    docker logs "$NAME" > "$RUN_DIR/server.log" 2>&1
    if curl -fsS http://localhost:8000/health > /dev/null; then
        if curl -fsS http://localhost:8000/v1/models > "$RUN_DIR/models.json" &&
            python3 -c 'import json,sys; assert any(m["id"] == "Qwen/Qwen3.5-9B" for m in json.load(open(sys.argv[1]))["data"])' "$RUN_DIR/models.json"; then
            ready=true
            exit 0
        fi
    fi
    if [ "$(docker inspect "$NAME" --format '{{.State.Running}}')" != true ]; then
        echo "Server failed; inspect $RUN_DIR/server.log" >&2; exit 1
    fi
    sleep 5
done
echo 'Readiness timeout; attempting owned service cleanup. Inspect server.log.' >&2
exit 1
