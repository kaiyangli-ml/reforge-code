#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
_REFORGE_CODE_MODEL_ARGS_WAS_SET="${CODE_MODEL_ARGS+x}"
source "${SCRIPT_DIR}/common.sh"

if [[ -z "${_REFORGE_CODE_MODEL_ARGS_WAS_SET}" && "${CODE_MODEL_BACKEND:-vllm}" == "vllm" && -n "${MODEL_PATH:-}" ]]; then
  CODE_MODEL_ARGS="pretrained=${MODEL_PATH},dtype=${VLLM_DTYPE:-bfloat16},gpu_memory_utilization=${VLLM_GPU_MEMORY_UTILIZATION:-0.92},tensor_parallel_size=${VLLM_TENSOR_PARALLEL_SIZE:-1}"
  if [[ -n "${VLLM_MAX_MODEL_LEN:-}" ]]; then
    CODE_MODEL_ARGS+=",max_model_len=${VLLM_MAX_MODEL_LEN}"
  fi
  if [[ -n "${VLLM_MAX_NUM_SEQS:-}" ]]; then
    CODE_MODEL_ARGS+=",max_num_seqs=${VLLM_MAX_NUM_SEQS}"
  fi
  if [[ -n "${VLLM_DISABLE_CUSTOM_ALL_REDUCE:-}" ]]; then
    CODE_MODEL_ARGS+=",disable_custom_all_reduce=${VLLM_DISABLE_CUSTOM_ALL_REDUCE}"
  fi
  export CODE_MODEL_ARGS
fi

exec "${REFORGE_LLAMA_EVAL_PYTHON:-python}" -m reforge_llama.eval.runner test "$@"
