#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash $0 {021|qwen3} {baseline|tic} [--bench-short|--bench-long] [--dry-run]" >&2
    exit 2
}
[[ $# -ge 2 ]] || usage
dry_run=0
if [[ ${!#} == --dry-run ]]; then
    dry_run=1
    set -- "${@:1:$#-1}"
fi
[[ $# == 2 || ( $# == 3 && $1 == qwen3 && ( $3 == --bench-short || $3 == --bench-long ) ) ]] || usage

max_tokens=327680
export SGLANG_SET_CPU_AFFINITY=0
case "$1" in
    021)
        model=021-32B-SFT-epoch4_fixed
        port=14426
        module=kernels.aligned
        export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512
        extra=(--mem-fraction-static 0.8 --chunked-prefill-size 2048
               --disable-shared-experts-fusion)
        ;;
    qwen3)
        model=Qwen3-30B-A3B
        port=14425
        module=titan_aligned
        export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024
        fraction=0.7
        if [[ ${3:-} == --bench-long ]]; then
            fraction=0.88
            max_tokens=544768
        fi
        extra=(--mem-fraction-static "$fraction" --chunked-prefill-size 1024 --disable-radix-cache)
        if [[ $# == 3 ]]; then
            export SGLANG_SET_CPU_AFFINITY=1
            export MCCL_SOCKET_IFNAME="${MCCL_SOCKET_IFNAME:-bond0}"
            export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-bond0}" GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-bond0}"
            DIST_PORT=${DIST_PORT:-27425}
            extra+=(--random-seed 42)
        fi
        ;;
    *) usage ;;
esac

# Do not inherit aligned flags from an earlier run in the same shell.
unset TITAN_SGLANG_ALIGNED_MODULE USE_RL_ALIGNED_ROPE USE_RL_ALIGNED_RMSNORM \
    USE_RL_ALIGNED_ATTENTION USE_RL_ALIGNED_MOE USE_RL_ALIGNED_LOG_PROB \
    TE_BATCH_INVARIANT_GEMM TORCH_MUDNN_BATCH_INVARIANT_GEMM
case "$2" in
    baseline) ;;
    tic)
        export TITAN_SGLANG_ALIGNED_MODULE="$module"
        export USE_RL_ALIGNED_RMSNORM=1 USE_RL_ALIGNED_ATTENTION=1
        export USE_RL_ALIGNED_MOE=1 USE_RL_ALIGNED_LOG_PROB=1
        export TE_BATCH_INVARIANT_GEMM=1 TORCH_MUDNN_BATCH_INVARIANT_GEMM=1
        if [[ $1 == qwen3 ]]; then
            export USE_RL_ALIGNED_ROPE=1
        elif [[ -d /home/RL-Kernel ]]; then
            export PYTHONPATH="/home/RL-Kernel${PYTHONPATH:+:$PYTHONPATH}"
        fi
        ;;
    *) usage ;;
esac

export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3}"
export CUDA_VISIBLE_DEVICES="$MUSA_VISIBLE_DEVICES"
export SGLANG_DEEPEP_BF16_DISPATCH=1 SGLANG_MOE_PADDING=1
export SGLANG_USE_MUSA_FUSED_KERNEL=1 SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export SGLANG_ENABLE_TORCH_INFERENCE_MODE=false
export CUDA_DEVICE_MAX_CONNECTIONS=1 MUSA_BLOCK_SCHEDULE_MODE=1 MUSA_LAUNCH_BLOCKING=0
export MCCL_PROTOS=2 MCCL_ALGOS=1 MCCL_CHECK_POINTERS=0 MCCL_BUFFSIZE=20971520
export MCCL_IB_GID_INDEX=3 MCCL_IB_TC=136 MCCL_IB_QPS_PER_CONNECTION=16
export MCCL_IB_TIMEOUT=20 MCCL_IB_RETRY_CNT=7 MCCL_CROSS_NIC=0 MCCL_NET_SHARED_BUFFERS=0
export NVSHMEM_ENABLE_NIC_PE_MAPPING=1 NVSHMEM_IBGDA_NIC_HANDLER=cpu
export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-eth0}" GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
if [[ -n ${SGLANG_IB_DEVICES:-} ]]; then
    extra+=(--disaggregation-ib-device "$SGLANG_IB_DEVICES")
fi

cmd=(
    python3 -m sglang.launch_server
    --model "${MODEL_PATH:-/ipfs/models/$model}" --served-model-name base-model
    --trust-remote-code --dtype bfloat16
    --host "${HOST:-127.0.0.1}" --port "${SERVER_PORT:-$port}"
    --dist-init-addr "127.0.0.1:${DIST_PORT:-23456}" --dist-timeout 1800
    --nnodes 1 --node-rank 0 --tp-size 4 --dp-size 4 --ep-size 4 --pp-size 1
    --enable-dp-attention --enable-dp-lm-head --attention-backend fa3
    --sampling-backend pytorch --moe-a2a-backend deepep --deepep-mode low_latency
    --moe-dense-tp-size 1 --max-running-requests 1024 --max-total-tokens "$max_tokens"
    --context-length 40960 --skip-server-warmup --disable-overlap-schedule
    --prefill-round-robin-balance --disable-piecewise-cuda-graph
    --cuda-graph-max-bs 64 --cuda-graph-bs {1..64}
    "${extra[@]}"
)

printf 'model=%s group=%s GPUs=%s module=%s aligned_rope=%s\n' \
    "$1" "$2" "$MUSA_VISIBLE_DEVICES" "${TITAN_SGLANG_ALIGNED_MODULE:-off}" "${USE_RL_ALIGNED_ROPE:-off}"
printf '%q ' "${cmd[@]}"
printf '\n'
if (( ! dry_run )); then
    exec "${cmd[@]}"
fi
