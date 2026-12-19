#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
ROOT_DIR="${REFORGE_LLAMA_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

_reforge_llama_resolve_conda_bin() {
  local env_name="$1"
  local bin_name="$2"
  local -a bases=()
  local conda_root=""
  local candidate=""

  if [[ -n "${CONDA_PREFIX:-}" ]]; then
    if [[ "${CONDA_PREFIX}" == */envs/* ]]; then
      bases+=("${CONDA_PREFIX%/envs/*}/envs")
    else
      bases+=("${CONDA_PREFIX}/envs")
    fi
  fi
  if [[ -n "${CONDA_EXE:-}" ]]; then
    conda_root="$(cd "$(dirname "${CONDA_EXE}")/.." 2>/dev/null && pwd || true)"
    if [[ -n "${conda_root}" ]]; then
      bases+=("${conda_root}/envs")
    fi
  fi
  bases+=("${HOME}/miniconda3/envs" "${HOME}/anaconda3/envs")

  local base
  for base in "${bases[@]}"; do
    candidate="${base}/${env_name}/bin/${bin_name}"
    if [[ -x "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  if command -v "${bin_name}" >/dev/null 2>&1; then
    command -v "${bin_name}"
    return 0
  fi
  printf '%s\n' "${bin_name}"
}

_reforge_llama_resolve_lm_eval_bin() {
  local py_bin="${REFORGE_LLAMA_EVAL_PYTHON:-}"
  local candidate=""
  if [[ -n "${py_bin}" ]]; then
    candidate="$(dirname "${py_bin}")/lm_eval"
    if [[ -x "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  fi
  _reforge_llama_resolve_conda_bin reforge-llama-lm-eval lm_eval
}

_reforge_llama_prepend_path() {
  local var_name="$1"
  local new_value="$2"
  if [[ -z "${new_value}" || ! -d "${new_value}" ]]; then
    return 0
  fi
  local old_value="${!var_name:-}"
  case ":${old_value}:" in
    *":${new_value}:"*) ;;
    *) export "${var_name}=${new_value}${old_value:+:${old_value}}" ;;
  esac
}

export REFORGE_LLAMA_ROOT="${ROOT_DIR}"
export REFORGE_LLAMA_DATA_ROOT="${REFORGE_LLAMA_DATA_ROOT:-${ROOT_DIR}/data}"
export REFORGE_LLAMA_ASSET_ROOT="${REFORGE_LLAMA_ASSET_ROOT:-${ROOT_DIR}/assets}"
export REFORGE_LLAMA_CACHE_ROOT="${REFORGE_LLAMA_CACHE_ROOT:-${ROOT_DIR}/artifacts/cache}"
export REFORGE_LLAMA_LM_EVAL_TASK_DIR="${REFORGE_LLAMA_LM_EVAL_TASK_DIR:-${ROOT_DIR}/scripts/eval/tasks/lm_eval}"
export REFORGE_LLAMA_SAFETY_EVAL_ROOT="${REFORGE_LLAMA_SAFETY_EVAL_ROOT:-${ROOT_DIR}/artifacts/cache/third_party/safety-eval-fork}"
export PYTHONPATH="${REFORGE_LLAMA_SRC_ROOT:-${ROOT_DIR}/src}${PYTHONPATH:+:${PYTHONPATH}}"

export REFORGE_LLAMA_GPU_LIST="${REFORGE_LLAMA_GPU_LIST:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
export REFORGE_LLAMA_EVAL_GPU_LIST="${REFORGE_LLAMA_EVAL_GPU_LIST:-${TEST_PARALLEL_GPU_LIST:-${REFORGE_LLAMA_GPU_LIST}}}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${REFORGE_LLAMA_EVAL_GPU_LIST}}"
export TEST_PARALLEL_GPU_LIST="${TEST_PARALLEL_GPU_LIST:-${REFORGE_LLAMA_EVAL_GPU_LIST}}"

export REFORGE_LLAMA_EVAL_PYTHON="${REFORGE_LLAMA_EVAL_PYTHON:-$(_reforge_llama_resolve_conda_bin reforge-llama-lm-eval python)}"
export REFORGE_LLAMA_CODE_EVAL_PYTHON="${REFORGE_LLAMA_CODE_EVAL_PYTHON:-${REFORGE_LLAMA_EVAL_PYTHON}}"
export REFORGE_LLAMA_SAFETY_EVAL_PYTHON="${REFORGE_LLAMA_SAFETY_EVAL_PYTHON:-$(_reforge_llama_resolve_conda_bin reforge-llama-safety-code-eval python)}"
export REFORGE_LLAMA_LM_EVAL_BIN="${REFORGE_LLAMA_LM_EVAL_BIN:-$(_reforge_llama_resolve_lm_eval_bin)}"

_reforge_llama_prepend_path LD_LIBRARY_PATH "$(cd "$(dirname "${REFORGE_LLAMA_EVAL_PYTHON}")/.." 2>/dev/null && pwd)/lib"
_reforge_llama_prepend_path LD_LIBRARY_PATH "$(cd "$(dirname "${REFORGE_LLAMA_CODE_EVAL_PYTHON}")/.." 2>/dev/null && pwd)/lib"
_reforge_llama_prepend_path LD_LIBRARY_PATH "$(cd "$(dirname "${REFORGE_LLAMA_SAFETY_EVAL_PYTHON}")/.." 2>/dev/null && pwd)/lib"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF}}"
export VLLM_DTYPE="${VLLM_DTYPE:-${REFORGE_LLAMA_VLLM_DTYPE:-bfloat16}}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-${REFORGE_LLAMA_VLLM_GPU_MEMORY_UTILIZATION:-0.70}}"
export VLLM_TENSOR_PARALLEL_SIZE="${VLLM_TENSOR_PARALLEL_SIZE:-${REFORGE_LLAMA_VLLM_TENSOR_PARALLEL_SIZE:-1}}"
export VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS-${REFORGE_LLAMA_VLLM_MAX_NUM_SEQS:-}}"
export VLLM_DISABLE_CUSTOM_ALL_REDUCE="${VLLM_DISABLE_CUSTOM_ALL_REDUCE-${REFORGE_LLAMA_VLLM_DISABLE_CUSTOM_ALL_REDUCE:-True}}"

export MMLU_VLLM_DTYPE="${MMLU_VLLM_DTYPE:-${VLLM_DTYPE}}"
export MMLU_VLLM_GPU_MEMORY_UTILIZATION="${MMLU_VLLM_GPU_MEMORY_UTILIZATION:-${VLLM_GPU_MEMORY_UTILIZATION}}"
export MMLU_VLLM_TENSOR_PARALLEL_SIZE="${MMLU_VLLM_TENSOR_PARALLEL_SIZE:-${VLLM_TENSOR_PARALLEL_SIZE}}"
export MMLU_VLLM_MAX_MODEL_LEN="${MMLU_VLLM_MAX_MODEL_LEN:-${REFORGE_LLAMA_MMLU_VLLM_MAX_MODEL_LEN:-4096}}"
export MMLU_VLLM_MAX_NUM_SEQS="${MMLU_VLLM_MAX_NUM_SEQS-${REFORGE_LLAMA_MMLU_VLLM_MAX_NUM_SEQS:-}}"
export MMLU_VLLM_DISABLE_CUSTOM_ALL_REDUCE="${MMLU_VLLM_DISABLE_CUSTOM_ALL_REDUCE:-${REFORGE_LLAMA_MMLU_VLLM_DISABLE_CUSTOM_ALL_REDUCE:-True}}"
