#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1214 on ONE DGX Spark (GB10), TP=1 (v2.2): the routed experts stream from the Spark's NVMe
# through the plugin's expert pool (VLLM_EXL3_MOE_DISK=$MODEL_DIR/onebox.json; README "One DGX Spark"). Same image and
# recipe knobs as dsv41_tp2.sh minus the cross-node ones (RDMA ring, NCCL fabric) and minus the experts' L2 prefetch
# (their banks are the pool now).
#
#   MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214-EXL3-2.6bpw-1xSpark ./dsv41_onebox.sh up    start, wait for /v1/models
#   TEXT_ONLY=0 MODEL_DIR=... ./dsv41_onebox.sh up                                          with image input
#   ./dsv41_onebox.sh status | logs | stats | down
# Knobs (env): NODE IMAGE SERVED PORT MAX_LEN MAX_SEQS MAX_BATCH UTIL KV_BYTES SPEC GRAPH TEXT_ONLY EXTRA DOCKER_ENV PLUGIN
#   POOL_GIB (overrides onebox.json's pool_gib through VLLM_EXL3_MOE_DISK_POOL_GIB)
set -euo pipefail
NODE=${NODE:-spark}
IMAGE=${IMAGE:-dsv41-serve:v7}
SERVED=${SERVED:-dsv41}; PORT=${PORT:-8000}
MAX_LEN=${MAX_LEN:-262144}; MAX_SEQS=${MAX_SEQS:-2}; UTIL=${UTIL:-0.88}
# prompt chunks: every chunk touches nearly all 384 experts of each layer, so a bigger chunk reads the missing experts
# once for more tokens
MAX_BATCH=${MAX_BATCH:-8192}
KV_BYTES=${KV_BYTES-2684354560}
SPEC=${SPEC-'{"method":"dspark","num_speculative_tokens":5}'}
GRAPH=${GRAPH:-'{"cudagraph_mode":"FULL_DECODE_ONLY"}'}
ENGRAM=${ENGRAM:-'{"cpu_offload":true,"dp_shared_memory":false,"disk_offload":true,"disk_threads":256}'}
KERNEL_CONFIG=${KERNEL_CONFIG:-'{"enable_flashinfer_autotune":false}'}
TEXT_ONLY=${TEXT_ONLY:-1}
LOAD_FORMAT=${LOAD_FORMAT:-auto}
POOL_GIB=${POOL_GIB:-}
# Depth policy conf (the confidence head alone), not 2x's conf+feat: the feature records come from the local draft
# argmax, which needs a vocab-sharded head (dspark.py _vocab_shard is None at TP=1), so the serve refuses
# VLLM_DSPARK_CONF_FEAT_HEAD here. VLLM_DSPARK_ROUND_MS stays the 2x round-cost table: a one-box table measured on
# fresh prompts was within noise of it (BENCHMARKS.md, one Spark). The decode hint reads up to 4 of the next layer's
# top-3 guessed experts while a layer runs (x1.044 per prompt on unseen prompts, output identical); the expert cache's
# half-life (64 tokens, x1.46 per prompt over 32,768 on unseen prompts) lives in the pack's onebox.json.
# PLUGIN=<a vllm_exl3_moe dir on the node>: mounted over the image's copy, to test a plugin before an image ships it.
# Empty (default): the image's own (v7 ships the expert pool).
PLUGIN=${PLUGIN:-}
EXTRA=${EXTRA:-}
RECIPE_ENV=${RECIPE_ENV-"EXL3_INT8_GEMV=0 VLLM_ONEBOX_HINT_M=3 VLLM_ONEBOX_HINT_MAX=4 VLLM_ONEBOX_HINT_FROM=3 VLLM_DSPARK_DEPTH_POLICY=conf VLLM_DSPARK_ROUND_MS=29.86,33.07,36.24,39.41,42.53,45.66 VLLM_DSPARK_DRAFT_MS=0 VLLM_DSPARK_MARKOV_CACHE=/root/.cache/markov_top_tokens.json EXL3_L2PF=attn,next VLLM_SHORT_CTX_BOUNDS=512,1025 EXL3_ROUTER=1 EXL3_L2PF_HC=1 VLLM_DSPARK_LOCAL_ARGMAX=1 EXL3_SMOE_FLAGS=-DSMOE_RUNFLAGS=1 VLLM_DSV41_MHC_OVERLAP=1 VLLM_ENGRAM_DISK_SPIN_MS=1000 EXL3_MROW_GROUPED=1 VLLM_EXL3_MOE_TF_PROMPT=1 TORCH_EXTENSIONS_DIR=/root/.cache/torch_extensions EXL3_L2PF_ORDER=1 VLLM_GREEDY_LOCAL_ARGMAX=1 VLLM_DSPARK_OWN_HEAD=1 VLLM_EXL3_HEAD_MROW=1 EXL3_ROWMM=1 VLLM_DSPARK_MARKOV_FUSED=1 VLLM_SM12X_BMM_STREAMS=1 VLLM_DSPARK_CONTEXT_KV_GROUPED=1 EXL3_L2PF_DRAFTER=1 VLLM_DSPARK_DEPTH_FUSED=1 VLLM_DSV41_SWA_BATCH=1"}
DOCKER_ENV=${DOCKER_ENV:-}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
NAME=dsv41-serve
cmd=${1:-status}
sh_() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$NODE" "$1"; }

case "$cmd" in
  up)
    : "${MODEL_DIR:?set MODEL_DIR (an onebox dir: onebox.json + experts/)}"
    sh_ "test -f '$MODEL_DIR/onebox.json'" || { echo "$MODEL_DIR/onebox.json missing on $NODE"; exit 1; }
    sh_ "docker image inspect $IMAGE >/dev/null 2>&1" || { echo "$IMAGE missing on $NODE"; exit 1; }
    sh_ "mkdir -p \$HOME/.cache/dsv41-serve" && scp -q "$REPO/data/dspark/markov_top_tokens.json" "$NODE:.cache/dsv41-serve/"
    DOCKER_ENV="VLLM_EXL3_MOE_DISK=$MODEL_DIR/onebox.json${POOL_GIB:+ VLLM_EXL3_MOE_DISK_POOL_GIB=$POOL_GIB}${DOCKER_ENV:+ $DOCKER_ENV}"
    envs=""; for kv in $RECIPE_ENV $DOCKER_ENV; do envs="$envs -e $kv"; done
    tmp=$(mktemp)
    {
      echo '#!/usr/bin/env bash'
      echo 'set -e'
      echo "exec vllm serve '$MODEL_DIR' --served-model-name '$SERVED' --host 0.0.0.0 --port $PORT \\"
      echo "  --tensor-parallel-size 1 --gpu-memory-utilization $UTIL --max-model-len $MAX_LEN --max-num-seqs $MAX_SEQS \\"
      echo "  --max-num-batched-tokens $MAX_BATCH --load-format $LOAD_FORMAT \\"
      echo "  --engram-config '$ENGRAM' --compilation-config '$GRAPH' --kernel-config '$KERNEL_CONFIG' \\"
      echo "  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 \\"
      [ -n "$SPEC" ] && echo "  --speculative-config '$SPEC' \\"
      [ -n "$KV_BYTES" ] && echo "  --kv-cache-memory-bytes $KV_BYTES \\"
      [ "$TEXT_ONLY" = 1 ] && echo "  --limit-mm-per-prompt '{\"image\":0}' \\"
      echo "  $EXTRA"
    } > "$tmp"
    scp -q -o BatchMode=yes "$tmp" "$NODE:/tmp/$NAME.sh"; rm -f "$tmp"
    # GB10: CUDA allocations do not reclaim page cache; compact so the pinned pool gets large pages
    sh_ "sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null; echo 1 | sudo -n tee /proc/sys/vm/compact_memory >/dev/null" \
      || echo "$NODE: page cache not dropped (needs passwordless sudo); the pool may land on small pages"
    sh_ "chmod +x /tmp/$NAME.sh; docker rm -f $NAME >/dev/null 2>&1
      docker run -d --name $NAME --network host --ipc host --shm-size 16g --gpus all \
        --ulimit memlock=-1 --ulimit stack=67108864 --restart no --entrypoint /bin/bash \
        -v '$MODEL_DIR':'$MODEL_DIR':ro -v /tmp/$NAME.sh:/serve.sh:ro -v \$HOME/.cache/dsv41-serve:/root/.cache \
        ${PLUGIN:+-v $PLUGIN:/usr/local/lib/python3.12/dist-packages/vllm_exl3_moe:ro} \
        -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
        -e VLLM_DISABLED_KERNELS=${VLLM_DISABLED_KERNELS:-FlashInferCutlassMxfp8LinearKernel} \
        -e HF_HUB_OFFLINE=1 $envs $IMAGE /serve.sh >/dev/null && echo '$NODE started'"
    t0=$(date +%s)
    until sh_ "curl -sf http://localhost:$PORT/v1/models >/dev/null 2>&1"; do
      st=$(sh_ "docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null" || echo false)
      [ "$st" = true ] || { echo "$NODE: container stopped"; sh_ "docker logs --tail 60 $NAME 2>&1"; exit 1; }
      sleep 15
    done
    echo "ready after $(( $(date +%s) - t0 )) s"
    echo "$NODE: $(sh_ "free -g | awk '/Mem:/{print \"used\", \$3, \"GiB, available\", \$7, \"GiB\"}'")"
    sh_ "docker logs $NAME 2>&1 | grep -a -E 'onebox' | tail -4" ;;
  down) sh_ "docker rm -f $NAME >/dev/null 2>&1; echo '$NODE down'" ;;
  logs) sh_ "docker logs --tail ${2:-60} $NAME 2>&1" ;;
  stats) sh_ "docker logs $NAME 2>&1 | grep -a 'onebox' | tail -${2:-10}" ;;
  status)
    echo "$NODE: $(sh_ "docker ps --filter name=$NAME --format '{{.Status}}'; free -g | awk '/Mem:/{print \"avail\", \$7, \"GiB\"}'" | tr '\n' ' ')"
    sh_ "curl -s http://localhost:$PORT/v1/models | head -c 300"; echo ;;
  *) echo "usage: $0 up|down|logs|stats|status"; exit 2 ;;
esac
