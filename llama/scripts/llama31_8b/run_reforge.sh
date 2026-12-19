#!/usr/bin/env bash
set -euo pipefail
ORIGINAL_ARGS=("$@")

MODEL_KEY="llama31_8b"
MODEL_NAME="Llama-3.1-8B"
BASE_MODEL_DEFAULT="meta-llama/Llama-3.1-8B"
TASK_NAMES_DEFAULT="instruction-math-coding-safety-multilingual"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$LLAMA_ROOT"

SUITE="5tasks"
SETTING=""
METHOD=""
SEED="${REFORGE_LLAMA_SEED:-0}"
TARGET_TRIALS=""
TRIALS_SET=0
DRY_RUN=0
SMOKE=0
SKIP_MODULE_CHECK=0
GPU_LIST="${REFORGE_LLAMA_GPU_LIST:-0,1,2,3,4,5,6,7}"
PARALLEL_WORKERS="${REFORGE_LLAMA_PARALLEL_WORKERS:-8}"
WORKER_GPU_LIST="${REFORGE_LLAMA_WORKER_GPU_LIST:-}"
WORKER_START_DELAY_SEC="${REFORGE_LLAMA_WORKER_START_DELAY_SEC:-60}"
PARALLEL_RESUME="${REFORGE_LLAMA_PARALLEL_RESUME:-0}"
RUN_FINAL_TEST="${REFORGE_LLAMA_RUN_FINAL_TEST:-1}"
FINAL_TEST_SKIP_WAIT="${REFORGE_LLAMA_FINAL_TEST_SKIP_WAIT:-1}"
STORAGE_URL="${REFORGE_LLAMA_STORAGE_URL:-}"
STUDY_NAME="${REFORGE_LLAMA_STUDY_NAME:-}"
DATA_ROOT="${REFORGE_LLAMA_DATA_ROOT:-${LLAMA_ROOT}/data}"
ASSET_ROOT="${REFORGE_LLAMA_ASSET_ROOT:-${LLAMA_ROOT}/assets}"
OUTPUT_ROOT="${REFORGE_LLAMA_OUTPUT_ROOT:-${LLAMA_ROOT}/outputs}"
CACHE_ROOT="${REFORGE_LLAMA_CACHE_ROOT:-${LLAMA_ROOT}/artifacts/cache}"
RUNNER_ROOT="${REFORGE_LLAMA_RUNNER_ROOT:-${LLAMA_ROOT}}"
SRC_ROOT="${REFORGE_LLAMA_SRC_ROOT:-${LLAMA_ROOT}/src}"
PYTHON_BIN_ENV_PROVIDED=0
if [[ -n "${REFORGE_LLAMA_PYTHON:-}" ]]; then
  PYTHON_BIN="$REFORGE_LLAMA_PYTHON"
  PYTHON_BIN_ENV_PROVIDED=1
elif [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="$PYTHON_BIN"
  PYTHON_BIN_ENV_PROVIDED=1
else
  PYTHON_BIN="python"
fi
BASE_MODEL="${REFORGE_LLAMA_BASE_MODEL:-$BASE_MODEL_DEFAULT}"
TASK_NAMES="${REFORGE_LLAMA_TASK_NAMES:-$TASK_NAMES_DEFAULT}"
ASSISTED_SHOT="${REFORGE_LLAMA_ASSISTED_SHOT:-1000}"
GRAM_ROOT="${REFORGE_LLAMA_GRAM_ROOT:-}"
AUTO_PREPARE_GRAMS="${REFORGE_LLAMA_AUTO_PREPARE_GRAMS:-1}"
GRAM_PREPARE_FORCE=0
GRAM_PREPARE_DEVICE="${REFORGE_LLAMA_GRAM_PREPARE_DEVICE:-auto}"
GRAM_PREPARE_NUM_THREADS="${REFORGE_LLAMA_GRAM_PREPARE_NUM_THREADS:-0}"
GRAM_PREPARE_MAX_SEQ_LENGTH="${REFORGE_LLAMA_GRAM_PREPARE_MAX_SEQ_LENGTH:-0}"
GRAM_PREPARE_DATASET_NUM_PROC="${REFORGE_LLAMA_GRAM_PREPARE_DATASET_NUM_PROC:-0}"
GRAM_PREPARE_BATCH_SIZE="${REFORGE_LLAMA_GRAM_PREPARE_BATCH_SIZE:-0}"
ANCHOR_MODEL_PATH=""
ANCHOR_MODEL_PATH_PROVIDED=0
ENTRY_MODULE=""
CONFIG_OVERRIDE=""
EXTRA_ARGS=()

usage() {
  cat <<USAGE
Usage:
  bash scripts/${MODEL_KEY}/run_reforge.sh --setting reforge_free --method tsv [options]
  bash scripts/${MODEL_KEY}/run_reforge.sh --setting reforge_assisted --method tsv [options]

Options:
  --suite, --task-suite 5tasks
  --setting reforge_free|reforge_assisted
  --method pretrained|ta|ties|regmean|tsv|wudi|iso_cts
  --seed N
  --target-trials N
  --trials N
  --gpu-list LIST
  --parallel-workers N
  --workers N
  --single-worker
  --worker-gpu-list LIST
  --worker-start-delay-sec SECONDS
  --study-name NAME
  --storage-url URL
  --resume / --fresh
  --run-final-test / --no-final-test
  --data-root PATH
  --asset-root PATH
  --output-root PATH
  --cache-root PATH
  --runner-root PATH
  --src-root PATH
  --base-model HF_OR_PATH
  --task-names TASKS
  --anchor-model-path PATH_OR_ID
  --shot N
  --gram-root PATH
  --prepare-grams / --no-prepare-grams
  --force-prepare-grams
  --gram-prepare-device auto|cpu|cuda|cuda:0
  --gram-prepare-num-threads N
  --gram-prepare-max-seq-length N
  --module PYTHON_MODULE
  --config PATH
  --dry-run
  --smoke
  --skip-module-check
  -- extra args passed to the Python entrypoint
USAGE
}

require_value() {
  local opt="$1"
  if [[ $# -lt 2 || -z "${2:-}" ]]; then
    echo "[REFORGE][llama] ${opt} requires a value." >&2
    exit 2
  fi
}

resolve_reforge_conda_bin() {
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

resolve_reforge_lm_eval_bin() {
  local py_bin="${1:-}"
  local candidate=""
  if [[ -n "${py_bin}" ]]; then
    candidate="$(dirname "${py_bin}")/lm_eval"
    if [[ -x "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  fi
  resolve_reforge_conda_bin reforge-llama-lm-eval lm_eval
}

if [[ "$PYTHON_BIN_ENV_PROVIDED" == "0" ]]; then
  PYTHON_BIN="$(resolve_reforge_conda_bin reforge-llama-merge python)"
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --suite|--task-suite)
      require_value "$1" "${2:-}"
      SUITE="$2"
      shift 2
      ;;
    --setting)
      require_value "$1" "${2:-}"
      SETTING="$2"
      shift 2
      ;;
    --method)
      require_value "$1" "${2:-}"
      METHOD="$2"
      shift 2
      ;;
    --seed)
      require_value "$1" "${2:-}"
      SEED="$2"
      shift 2
      ;;
    --target-trials|--target-complete-trials|--trials)
      require_value "$1" "${2:-}"
      TARGET_TRIALS="$2"
      TRIALS_SET=1
      shift 2
      ;;
    --gpu-list|--gpus)
      require_value "$1" "${2:-}"
      GPU_LIST="$2"
      shift 2
      ;;
    --parallel-workers|--workers)
      require_value "$1" "${2:-}"
      PARALLEL_WORKERS="$2"
      shift 2
      ;;
    --single-worker)
      PARALLEL_WORKERS=1
      shift
      ;;
    --worker-gpu-list)
      require_value "$1" "${2:-}"
      WORKER_GPU_LIST="$2"
      shift 2
      ;;
    --worker-start-delay-sec)
      require_value "$1" "${2:-}"
      WORKER_START_DELAY_SEC="$2"
      shift 2
      ;;
    --study-name)
      require_value "$1" "${2:-}"
      STUDY_NAME="$2"
      shift 2
      ;;
    --storage-url)
      require_value "$1" "${2:-}"
      STORAGE_URL="$2"
      shift 2
      ;;
    --resume|--load-if-exists)
      PARALLEL_RESUME=1
      shift
      ;;
    --fresh|--reset-study-if-exists)
      PARALLEL_RESUME=0
      shift
      ;;
    --run-final-test)
      RUN_FINAL_TEST=1
      shift
      ;;
    --no-final-test)
      RUN_FINAL_TEST=0
      shift
      ;;
    --final-test-skip-wait)
      FINAL_TEST_SKIP_WAIT=1
      shift
      ;;
    --final-test-wait)
      FINAL_TEST_SKIP_WAIT=0
      shift
      ;;
    --data-root)
      require_value "$1" "${2:-}"
      DATA_ROOT="$2"
      shift 2
      ;;
    --asset-root)
      require_value "$1" "${2:-}"
      ASSET_ROOT="$2"
      shift 2
      ;;
    --output-root)
      require_value "$1" "${2:-}"
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --cache-root)
      require_value "$1" "${2:-}"
      CACHE_ROOT="$2"
      shift 2
      ;;
    --runner-root)
      require_value "$1" "${2:-}"
      RUNNER_ROOT="$2"
      shift 2
      ;;
    --src-root)
      require_value "$1" "${2:-}"
      SRC_ROOT="$2"
      shift 2
      ;;
    --python-bin)
      require_value "$1" "${2:-}"
      PYTHON_BIN="$2"
      shift 2
      ;;
    --base-model)
      require_value "$1" "${2:-}"
      BASE_MODEL="$2"
      shift 2
      ;;
    --task-names)
      require_value "$1" "${2:-}"
      TASK_NAMES="$2"
      shift 2
      ;;
    --anchor-model-path|--anchor-path)
      require_value "$1" "${2:-}"
      ANCHOR_MODEL_PATH="$2"
      ANCHOR_MODEL_PATH_PROVIDED=1
      shift 2
      ;;
    --shot|--assisted-shot)
      require_value "$1" "${2:-}"
      ASSISTED_SHOT="$2"
      shift 2
      ;;
    --gram-root)
      require_value "$1" "${2:-}"
      GRAM_ROOT="$2"
      shift 2
      ;;
    --prepare-grams)
      AUTO_PREPARE_GRAMS=1
      shift
      ;;
    --no-prepare-grams)
      AUTO_PREPARE_GRAMS=0
      shift
      ;;
    --force-prepare-grams)
      GRAM_PREPARE_FORCE=1
      shift
      ;;
    --gram-prepare-device)
      require_value "$1" "${2:-}"
      GRAM_PREPARE_DEVICE="$2"
      shift 2
      ;;
    --gram-prepare-num-threads)
      require_value "$1" "${2:-}"
      GRAM_PREPARE_NUM_THREADS="$2"
      shift 2
      ;;
    --gram-prepare-max-seq-length)
      require_value "$1" "${2:-}"
      GRAM_PREPARE_MAX_SEQ_LENGTH="$2"
      shift 2
      ;;
    --gram-prepare-dataset-num-proc)
      require_value "$1" "${2:-}"
      GRAM_PREPARE_DATASET_NUM_PROC="$2"
      shift 2
      ;;
    --gram-prepare-batch-size)
      require_value "$1" "${2:-}"
      GRAM_PREPARE_BATCH_SIZE="$2"
      shift 2
      ;;
    --module|--entrypoint-module)
      require_value "$1" "${2:-}"
      ENTRY_MODULE="$2"
      shift 2
      ;;
    --config)
      require_value "$1" "${2:-}"
      CONFIG_OVERRIDE="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --smoke)
      SMOKE=1
      shift
      ;;
    --skip-module-check)
      SKIP_MODULE_CHECK=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS=("$@")
      break
      ;;
    *)
      echo "[REFORGE][llama] unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

SETTING="${SETTING,,}"
METHOD="${METHOD,,}"
METHOD="${METHOD//-/_}"
GPU_LIST="${GPU_LIST// /,}"
if [[ -z "$WORKER_GPU_LIST" ]]; then
  WORKER_GPU_LIST="$GPU_LIST"
fi
WORKER_GPU_LIST="${WORKER_GPU_LIST// /,}"
GPU_COUNT="$(awk -F',' '{print NF}' <<< "$GPU_LIST")"
GPU_COUNT="${GPU_COUNT:-8}"
if ! [[ "$PARALLEL_WORKERS" =~ ^[0-9]+$ ]] || (( PARALLEL_WORKERS < 1 )); then
  echo "[REFORGE][llama] --parallel-workers must be a positive integer, got: $PARALLEL_WORKERS" >&2
  exit 2
fi
if ! [[ "$WORKER_START_DELAY_SEC" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "[REFORGE][llama] --worker-start-delay-sec must be numeric, got: $WORKER_START_DELAY_SEC" >&2
  exit 2
fi
VLLM_TP="${REFORGE_LLAMA_VLLM_TENSOR_PARALLEL_SIZE:-${VLLM_TENSOR_PARALLEL_SIZE:-1}}"
REFORGE_LLAMA_ROOT_ENV="${REFORGE_LLAMA_ROOT:-$LLAMA_ROOT}"
REFORGE_LLAMA_EVAL_GPU_LIST_ENV="${REFORGE_LLAMA_EVAL_GPU_LIST:-${TEST_PARALLEL_GPU_LIST:-$GPU_LIST}}"
REFORGE_LLAMA_LM_EVAL_TASK_DIR_ENV="${REFORGE_LLAMA_LM_EVAL_TASK_DIR:-${LLAMA_ROOT}/scripts/eval/tasks/lm_eval}"
REFORGE_LLAMA_SAFETY_EVAL_ROOT_ENV="${REFORGE_LLAMA_SAFETY_EVAL_ROOT:-${LLAMA_ROOT}/artifacts/cache/third_party/safety-eval-fork}"
REFORGE_LLAMA_EVAL_PYTHON_ENV="${REFORGE_LLAMA_EVAL_PYTHON:-$(resolve_reforge_conda_bin reforge-llama-lm-eval python)}"
REFORGE_LLAMA_CODE_EVAL_PYTHON_ENV="${REFORGE_LLAMA_CODE_EVAL_PYTHON:-${REFORGE_LLAMA_EVAL_PYTHON_ENV}}"
REFORGE_LLAMA_SAFETY_EVAL_PYTHON_ENV="${REFORGE_LLAMA_SAFETY_EVAL_PYTHON:-$(resolve_reforge_conda_bin reforge-llama-safety-code-eval python)}"
REFORGE_LLAMA_LM_EVAL_BIN_ENV="${REFORGE_LLAMA_LM_EVAL_BIN:-$(resolve_reforge_lm_eval_bin "${REFORGE_LLAMA_EVAL_PYTHON_ENV}")}"
PYTORCH_CUDA_ALLOC_CONF_ENV="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
PYTORCH_ALLOC_CONF_ENV="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF_ENV}}"
VLLM_DTYPE_ENV="${VLLM_DTYPE:-${REFORGE_LLAMA_VLLM_DTYPE:-bfloat16}}"
VLLM_GPU_MEMORY_UTILIZATION_ENV="${VLLM_GPU_MEMORY_UTILIZATION:-${REFORGE_LLAMA_VLLM_GPU_MEMORY_UTILIZATION:-0.70}}"
VLLM_MAX_MODEL_LEN_ENV="${VLLM_MAX_MODEL_LEN:-${REFORGE_LLAMA_VLLM_MAX_MODEL_LEN:-}}"
VLLM_MAX_NUM_SEQS_ENV="${VLLM_MAX_NUM_SEQS-${REFORGE_LLAMA_VLLM_MAX_NUM_SEQS:-}}"
VLLM_DISABLE_CUSTOM_ALL_REDUCE_ENV="${VLLM_DISABLE_CUSTOM_ALL_REDUCE-${REFORGE_LLAMA_VLLM_DISABLE_CUSTOM_ALL_REDUCE:-True}}"

if [[ -z "$SETTING" || -z "$METHOD" ]]; then
  echo "[REFORGE][llama] --setting and --method are required." >&2
  usage >&2
  exit 2
fi

case "$SUITE" in
  5tasks) ;;
  *)
    echo "[REFORGE][llama] unsupported suite: $SUITE" >&2
    exit 2
    ;;
esac

case "$SETTING" in
  reforge_free|reforge_assisted) ;;
  *)
    echo "[REFORGE][llama] unsupported setting: $SETTING" >&2
    echo "[REFORGE][llama] use one of: reforge_free, reforge_assisted" >&2
    exit 2
    ;;
esac

case "$METHOD" in
  pretrained|ta|ties|regmean|tsv|wudi|iso_cts) ;;
  *)
    echo "[REFORGE][llama] unsupported method: $METHOD" >&2
    exit 2
    ;;
esac

if [[ -z "$TARGET_TRIALS" ]]; then
  TARGET_TRIALS=100
fi
if [[ "$SMOKE" == "1" && "$TRIALS_SET" == "0" ]]; then
  TARGET_TRIALS=1
fi
if [[ "$SMOKE" == "1" && "$SETTING" == "reforge_assisted" && "${REFORGE_LLAMA_ASSISTED_SHOT:-}" == "" ]]; then
  ASSISTED_SHOT="${REFORGE_LLAMA_SMOKE_ASSISTED_SHOT:-8}"
fi

CONFIG="$CONFIG_OVERRIDE"
if [[ -z "$CONFIG" ]]; then
  CONFIG="${LLAMA_ROOT}/configs/${MODEL_KEY}/${SUITE}/${SETTING}_${METHOD}.yaml"
elif [[ "$CONFIG" != /* ]]; then
  CONFIG="${LLAMA_ROOT}/${CONFIG}"
fi
if [[ ! -f "$CONFIG" ]]; then
  echo "[REFORGE][llama] missing config: $CONFIG" >&2
  exit 1
fi

if [[ -z "$ENTRY_MODULE" ]]; then
  case "$SETTING" in
    reforge_free) ENTRY_MODULE="${REFORGE_LLAMA_REFORGE_FREE_MODULE:-reforge_llama.bo.main_reforge_free}" ;;
    reforge_assisted) ENTRY_MODULE="${REFORGE_LLAMA_REFORGE_ASSISTED_MODULE:-reforge_llama.bo.main_reforge_assisted}" ;;
  esac
fi

if [[ -z "$ANCHOR_MODEL_PATH" ]]; then
  if [[ "$METHOD" == "pretrained" ]]; then
    ANCHOR_MODEL_PATH="$BASE_MODEL"
    ANCHOR_LOAD_MODE="base_model"
  else
    ANCHOR_MODEL_PATH="${ASSET_ROOT}/${MODEL_KEY}/${SUITE}/anchors/${METHOD}"
    ANCHOR_LOAD_MODE="model_dir"
  fi
else
  ANCHOR_LOAD_MODE="model_dir"
fi

RUN_NAME="${SETTING}_${METHOD}"
OUT_SUFFIX=""
if [[ "$SMOKE" == "1" ]]; then
  OUT_SUFFIX="_smoke"
fi
OUT_DIR="${OUTPUT_ROOT}/${MODEL_KEY}/${SUITE}/${RUN_NAME}/seed${SEED}${OUT_SUFFIX}"
RUN_CACHE_ROOT="${CACHE_ROOT}/${MODEL_KEY}/${SUITE}/${RUN_NAME}/seed${SEED}${OUT_SUFFIX}"
ASSISTED_CACHE_DIR="${RUN_CACHE_ROOT}/assisted"
GRAM_ROOT="${GRAM_ROOT:-${CACHE_ROOT}/grams}"
GRAM_DIR="${GRAM_ROOT}/${MODEL_KEY}/${SUITE}/seed${SEED}"
GPU_ID="${WORKER_GPU_LIST%%,*}"
GPU_ID="${GPU_ID:-0}"
if [[ -z "$STUDY_NAME" ]]; then
  STUDY_NAME="bo_${MODEL_KEY}_${SUITE}_${RUN_NAME}_seed${SEED}${OUT_SUFFIX}"
fi
if [[ -z "$STORAGE_URL" ]]; then
  STORAGE_URL="sqlite:////${RUN_CACHE_ROOT#/}/optuna_shared.db"
fi
WORKER_LOG_DIR="${OUT_DIR}/worker_logs"

CMD=(
  "$PYTHON_BIN" -m "$ENTRY_MODULE"
  --config "$CONFIG"
  --model-key "$MODEL_KEY"
  --model "$MODEL_NAME"
  --base-model "$BASE_MODEL"
  --suite "$SUITE"
  --setting "$SETTING"
  --method "$METHOD"
  --task-names "$TASK_NAMES"
  --seed "$SEED"
  --anchor-model-path "$ANCHOR_MODEL_PATH"
)

if [[ "$SETTING" == "reforge_free" ]]; then
  CMD+=(
    --target-trials "$TARGET_TRIALS"
    --cache-root "$RUN_CACHE_ROOT"
    --gpu-list "$GPU_LIST"
    --final-test-gpu-list "$GPU_LIST"
    --task-names "$TASK_NAMES"
  )
else
  CMD+=(
    --target-trials "$TARGET_TRIALS"
    --cache-root "$RUN_CACHE_ROOT"
    --gpu-list "$GPU_LIST"
    --final-test-gpu-list "$GPU_LIST"
    --task-names "$TASK_NAMES"
    --gram-shot "$ASSISTED_SHOT"
    --gram-dir "$GRAM_DIR"
    --gram-prepare-device "$GRAM_PREPARE_DEVICE"
    --gram-prepare-num-threads "$GRAM_PREPARE_NUM_THREADS"
    --gram-prepare-max-seq-length "$GRAM_PREPARE_MAX_SEQ_LENGTH"
    --gram-prepare-dataset-num-proc "$GRAM_PREPARE_DATASET_NUM_PROC"
    --gram-prepare-batch-size "$GRAM_PREPARE_BATCH_SIZE"
  )
  if [[ "$AUTO_PREPARE_GRAMS" == "1" ]]; then
    CMD+=(--auto-prepare-grams)
  else
    CMD+=(--no-auto-prepare-grams)
  fi
  if [[ "$GRAM_PREPARE_FORCE" == "1" ]]; then
    CMD+=(--force-prepare-grams)
  fi
fi
if [[ "$SMOKE" == "1" ]]; then
  CMD+=(--smoke)
fi

if [[ "$RUN_FINAL_TEST" == "1" ]]; then
  CMD+=(--run-test-after-complete)
fi

make_reforge_cmd() {
  local cmd_gpu="$1"
  local cmd_output_dir="$2"
  shift 2
  REFORGE_CMD=(
    "${CMD[@]}"
    --gpu-id "$cmd_gpu"
    --output-dir "$cmd_output_dir"
    "${EXTRA_ARGS[@]}"
    "$@"
  )
}

print_resolved() {
  echo "[REFORGE][llama] root=$LLAMA_ROOT"
  echo "[REFORGE][llama] config=$CONFIG"
  echo "[REFORGE][llama] model_key=$MODEL_KEY"
  echo "[REFORGE][llama] model=$MODEL_NAME"
  echo "[REFORGE][llama] suite=$SUITE"
  echo "[REFORGE][llama] setting=$SETTING"
  echo "[REFORGE][llama] method=$METHOD"
  echo "[REFORGE][llama] seed=$SEED"
  echo "[REFORGE][llama] target_trials=$TARGET_TRIALS"
  echo "[REFORGE][llama] gpu_list=$GPU_LIST"
  echo "[REFORGE][llama] parallel_workers=$PARALLEL_WORKERS"
  echo "[REFORGE][llama] worker_gpu_list=$WORKER_GPU_LIST"
  echo "[REFORGE][llama] worker_start_delay_sec=$WORKER_START_DELAY_SEC"
  echo "[REFORGE][llama] study_name=$STUDY_NAME"
  echo "[REFORGE][llama] storage_url=$STORAGE_URL"
  echo "[REFORGE][llama] parallel_resume=$PARALLEL_RESUME"
  echo "[REFORGE][llama] run_final_test=$RUN_FINAL_TEST"
  echo "[REFORGE][llama] eval_gpu_list=$REFORGE_LLAMA_EVAL_GPU_LIST_ENV"
  echo "[REFORGE][llama] vllm_tensor_parallel_size=$VLLM_TP"
  echo "[REFORGE][llama] vllm_gpu_memory_utilization=$VLLM_GPU_MEMORY_UTILIZATION_ENV"
  echo "[REFORGE][llama] vllm_max_model_len=${VLLM_MAX_MODEL_LEN_ENV:-eval-step-default}"
  echo "[REFORGE][llama] vllm_max_num_seqs=${VLLM_MAX_NUM_SEQS_ENV:-vllm-default}"
  echo "[REFORGE][llama] data_root=$DATA_ROOT"
  echo "[REFORGE][llama] asset_root=$ASSET_ROOT"
  echo "[REFORGE][llama] cache_root=$RUN_CACHE_ROOT"
  echo "[REFORGE][llama] output_dir=$OUT_DIR"
  echo "[REFORGE][llama] module=$ENTRY_MODULE"
  echo "[REFORGE][llama] python_bin=$PYTHON_BIN"
  echo "[REFORGE][llama] eval_python=$REFORGE_LLAMA_EVAL_PYTHON_ENV"
  echo "[REFORGE][llama] code_eval_python=$REFORGE_LLAMA_CODE_EVAL_PYTHON_ENV"
  echo "[REFORGE][llama] safety_eval_python=$REFORGE_LLAMA_SAFETY_EVAL_PYTHON_ENV"
  echo "[REFORGE][llama] lm_eval_bin=$REFORGE_LLAMA_LM_EVAL_BIN_ENV"
  echo "[REFORGE][llama] pytorch_cuda_alloc_conf=$PYTORCH_CUDA_ALLOC_CONF_ENV"
  if [[ "$SETTING" == "reforge_assisted" ]]; then
    echo "[REFORGE][llama] gram_dir=$GRAM_DIR"
    echo "[REFORGE][llama] gram_shot=$ASSISTED_SHOT"
    echo "[REFORGE][llama] auto_prepare_grams=$AUTO_PREPARE_GRAMS"
  fi
  echo "[REFORGE][llama] command:"
  make_reforge_cmd "$GPU_ID" "$OUT_DIR"
  printf ' %q' "${REFORGE_CMD[@]}"
  echo
}

task_list_for_grams() {
  local raw="${TASK_NAMES//,/-}"
  local old_ifs="$IFS"
  IFS='-'
  read -ra parts <<< "$raw"
  IFS="$old_ifs"
  for task in "${parts[@]}"; do
    case "$task" in
      instruction|math|coding|safety|multilingual) printf '%s\n' "$task" ;;
      code|coda) printf '%s\n' "coding" ;;
      safe) printf '%s\n' "safety" ;;
      multi) printf '%s\n' "multilingual" ;;
      instr|if) printf '%s\n' "instruction" ;;
    esac
  done
}

gram_files_ready() {
  local task
  while IFS= read -r task; do
    [[ -z "$task" ]] && continue
    if [[ ! -f "${GRAM_DIR}/${task}_${ASSISTED_SHOT}_shot_gram.pkl" ]]; then
      return 1
    fi
  done < <(task_list_for_grams)
  return 0
}

prepare_assisted_grams() {
  if [[ "$SETTING" != "reforge_assisted" ]]; then
    return 0
  fi
  if [[ "$GRAM_PREPARE_FORCE" == "0" ]] && gram_files_ready; then
    echo "[REFORGE][llama] assisted grams already present: $GRAM_DIR"
    return 0
  fi
  if [[ "$AUTO_PREPARE_GRAMS" != "1" ]]; then
    if [[ "$DRY_RUN" == "1" ]]; then
      echo "[REFORGE][llama] assisted grams are missing and auto_prepare_grams=0: $GRAM_DIR"
      return 0
    fi
    echo "[REFORGE][llama] missing assisted grams under $GRAM_DIR" >&2
    echo "[REFORGE][llama] rerun without --no-prepare-grams or prepare them manually." >&2
    return 1
  fi
  PREPARE_CMD=(
    "$PYTHON_BIN" -m reforge_llama.setup.prepare_assisted_grams
    --model-key "$MODEL_KEY"
    --suite "$SUITE"
    --seed "$SEED"
    --base-model "$BASE_MODEL"
    --task-names "$TASK_NAMES"
    --shot "$ASSISTED_SHOT"
    --output-dir "$GRAM_DIR"
    --device "$GRAM_PREPARE_DEVICE"
    --num-threads "$GRAM_PREPARE_NUM_THREADS"
    --max-seq-length "$GRAM_PREPARE_MAX_SEQ_LENGTH"
    --dataset-num-proc "$GRAM_PREPARE_DATASET_NUM_PROC"
    --batch-size "$GRAM_PREPARE_BATCH_SIZE"
  )
  if [[ "$GRAM_PREPARE_FORCE" == "1" ]]; then
    PREPARE_CMD+=(--force)
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    PREPARE_CMD+=(--dry-run)
    echo "[REFORGE][llama] assisted gram prepare command:"
    printf ' %q' "${PREPARE_CMD[@]}"
    echo
    return 0
  fi
  echo "[REFORGE][llama] preparing assisted grams..."
  (
    cd "$RUNNER_ROOT"
    export PYTHONPATH="${SRC_ROOT}:${RUNNER_ROOT}:${PYTHONPATH:-}"
    export CUDA_VISIBLE_DEVICES="$GPU_LIST"
    export REFORGE_LLAMA_GPU_LIST="$GPU_LIST"
    "${PREPARE_CMD[@]}"
  )
}

module_available() {
  PYTHONPATH="${SRC_ROOT}:${RUNNER_ROOT}:${PYTHONPATH:-}" "$PYTHON_BIN" - "$ENTRY_MODULE" <<'PY'
import importlib.util
import sys
try:
    spec = importlib.util.find_spec(sys.argv[1])
except ModuleNotFoundError:
    spec = None
sys.exit(0 if spec else 1)
PY
}

write_resolved_config() {
  RESOLVED_CONFIG_PATH="${OUT_DIR}/config.resolved.json" \
  CONFIG_PATH="$CONFIG" \
  MODEL_KEY_ENV="$MODEL_KEY" \
  MODEL_NAME_ENV="$MODEL_NAME" \
  BASE_MODEL_ENV="$BASE_MODEL" \
  SUITE_ENV="$SUITE" \
  SETTING_ENV="$SETTING" \
  METHOD_ENV="$METHOD" \
  SEED_ENV="$SEED" \
  TARGET_TRIALS_ENV="$TARGET_TRIALS" \
  TASK_NAMES_ENV="$TASK_NAMES" \
  DATA_ROOT_ENV="$DATA_ROOT" \
  ASSET_ROOT_ENV="$ASSET_ROOT" \
  OUTPUT_DIR_ENV="$OUT_DIR" \
  CACHE_ROOT_ENV="$RUN_CACHE_ROOT" \
  GPU_LIST_ENV="$GPU_LIST" \
  PARALLEL_WORKERS_ENV="$PARALLEL_WORKERS" \
  WORKER_GPU_LIST_ENV="$WORKER_GPU_LIST" \
  WORKER_START_DELAY_SEC_ENV="$WORKER_START_DELAY_SEC" \
  STUDY_NAME_ENV="$STUDY_NAME" \
  STORAGE_URL_ENV="$STORAGE_URL" \
  PARALLEL_RESUME_ENV="$PARALLEL_RESUME" \
  RUN_FINAL_TEST_ENV="$RUN_FINAL_TEST" \
  ENTRY_MODULE_ENV="$ENTRY_MODULE" \
  ANCHOR_MODEL_PATH_ENV="$ANCHOR_MODEL_PATH" \
  ANCHOR_LOAD_MODE_ENV="$ANCHOR_LOAD_MODE" \
  ASSISTED_SHOT_ENV="$ASSISTED_SHOT" \
  GRAM_DIR_ENV="$GRAM_DIR" \
  ASSISTED_CACHE_DIR_ENV="$ASSISTED_CACHE_DIR" \
  SMOKE_ENV="$SMOKE" \
  "$PYTHON_BIN" - <<'PY'
import json
import os
from pathlib import Path

path = Path(os.environ["RESOLVED_CONFIG_PATH"])
payload = {
    "config": os.environ["CONFIG_PATH"],
    "model_key": os.environ["MODEL_KEY_ENV"],
    "model": os.environ["MODEL_NAME_ENV"],
    "base_model": os.environ["BASE_MODEL_ENV"],
    "suite": os.environ["SUITE_ENV"],
    "setting": os.environ["SETTING_ENV"],
    "method": os.environ["METHOD_ENV"],
    "seed": int(os.environ["SEED_ENV"]),
    "target_trials": int(os.environ["TARGET_TRIALS_ENV"]),
    "task_names": os.environ["TASK_NAMES_ENV"],
    "data_root": os.environ["DATA_ROOT_ENV"],
    "asset_root": os.environ["ASSET_ROOT_ENV"],
    "output_dir": os.environ["OUTPUT_DIR_ENV"],
    "cache_root": os.environ["CACHE_ROOT_ENV"],
    "gpu_list": os.environ["GPU_LIST_ENV"],
    "parallel_workers": int(os.environ["PARALLEL_WORKERS_ENV"]),
    "worker_gpu_list": os.environ["WORKER_GPU_LIST_ENV"],
    "worker_start_delay_sec": float(os.environ["WORKER_START_DELAY_SEC_ENV"]),
    "study_name": os.environ["STUDY_NAME_ENV"],
    "storage_url": os.environ["STORAGE_URL_ENV"],
    "parallel_resume": os.environ["PARALLEL_RESUME_ENV"] == "1",
    "run_final_test": os.environ["RUN_FINAL_TEST_ENV"] == "1",
    "entrypoint_module": os.environ["ENTRY_MODULE_ENV"],
    "anchor_model_path": os.environ["ANCHOR_MODEL_PATH_ENV"],
    "anchor_load_mode": os.environ["ANCHOR_LOAD_MODE_ENV"],
    "smoke": os.environ["SMOKE_ENV"] == "1",
}
if payload["setting"] == "reforge_assisted":
    payload.update({
        "shot": int(os.environ["ASSISTED_SHOT_ENV"]),
        "gram_dir": os.environ["GRAM_DIR_ENV"],
        "assisted_cache_dir": os.environ["ASSISTED_CACHE_DIR_ENV"],
    })
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")
PY
}

verify_required_assets() {
  if [[ "$METHOD" == "pretrained" ]]; then
    return 0
  fi
  if [[ "$ANCHOR_MODEL_PATH_PROVIDED" == "1" ]]; then
    if [[ "$ANCHOR_MODEL_PATH" == /* || "$ANCHOR_MODEL_PATH" == ./* || "$ANCHOR_MODEL_PATH" == ../* ]]; then
      if [[ ! -d "$ANCHOR_MODEL_PATH" ]]; then
        echo "[REFORGE][llama] anchor model path does not exist: $ANCHOR_MODEL_PATH" >&2
        exit 1
      fi
    fi
    return 0
  fi
  if [[ ! -d "$ANCHOR_MODEL_PATH" ]]; then
    echo "[REFORGE][llama] missing anchor asset: $ANCHOR_MODEL_PATH" >&2
    echo "[REFORGE][llama] download anchors with:" >&2
    echo "[REFORGE][llama]   bash scripts/setup/download_assets.sh --model-key $MODEL_KEY" >&2
    echo "[REFORGE][llama] or pass --anchor-model-path PATH_OR_HF_ID." >&2
    exit 1
  fi
}

sqlite_path_from_url() {
  local url="$1"
  local prefix="sqlite:///"
  if [[ "$url" == "$prefix"* ]]; then
    printf '%s\n' "${url#${prefix}}"
  fi
}

run_in_reforge_env() (
  cd "$RUNNER_ROOT"
  local run_gpu_list="${REFORGE_LLAMA_RUN_GPU_LIST_OVERRIDE:-$GPU_LIST}"
  local run_eval_gpu_list="${REFORGE_LLAMA_RUN_EVAL_GPU_LIST_OVERRIDE:-$REFORGE_LLAMA_EVAL_GPU_LIST_ENV}"
  export PYTHONPATH="${SRC_ROOT}:${RUNNER_ROOT}:${PYTHONPATH:-}"
  export CUDA_VISIBLE_DEVICES="$run_gpu_list"
  export REFORGE_LLAMA_ROOT="$REFORGE_LLAMA_ROOT_ENV"
  export REFORGE_LLAMA_DATA_ROOT="$DATA_ROOT"
  export REFORGE_LLAMA_ASSET_ROOT="$ASSET_ROOT"
  export REFORGE_LLAMA_OUTPUT_ROOT="$OUTPUT_ROOT"
  export REFORGE_LLAMA_EVAL_GPU_LIST="$run_eval_gpu_list"
  if [[ -n "${REFORGE_LLAMA_RUN_EVAL_GPU_LIST_OVERRIDE:-}" ]]; then
    export TEST_PARALLEL_GPU_LIST="$run_eval_gpu_list"
  else
    export TEST_PARALLEL_GPU_LIST="${TEST_PARALLEL_GPU_LIST:-$run_eval_gpu_list}"
  fi
  export REFORGE_LLAMA_CONFIG="$CONFIG"
  export REFORGE_LLAMA_OUTPUT_DIR="$OUT_DIR"
  export REFORGE_LLAMA_CACHE_ROOT="$RUN_CACHE_ROOT"
  export REFORGE_LLAMA_GPU_LIST="$run_gpu_list"
  export REFORGE_LLAMA_EVAL_PYTHON="$REFORGE_LLAMA_EVAL_PYTHON_ENV"
  export REFORGE_LLAMA_CODE_EVAL_PYTHON="$REFORGE_LLAMA_CODE_EVAL_PYTHON_ENV"
  export REFORGE_LLAMA_SAFETY_EVAL_PYTHON="$REFORGE_LLAMA_SAFETY_EVAL_PYTHON_ENV"
  export REFORGE_LLAMA_LM_EVAL_BIN="$REFORGE_LLAMA_LM_EVAL_BIN_ENV"
  export REFORGE_LLAMA_LM_EVAL_TASK_DIR="$REFORGE_LLAMA_LM_EVAL_TASK_DIR_ENV"
  export REFORGE_LLAMA_SAFETY_EVAL_ROOT="$REFORGE_LLAMA_SAFETY_EVAL_ROOT_ENV"
  export PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF_ENV"
  export PYTORCH_ALLOC_CONF="$PYTORCH_ALLOC_CONF_ENV"
  export VLLM_DTYPE="$VLLM_DTYPE_ENV"
  export VLLM_GPU_MEMORY_UTILIZATION="$VLLM_GPU_MEMORY_UTILIZATION_ENV"
  export VLLM_TENSOR_PARALLEL_SIZE="$VLLM_TP"
  export REFORGE_LLAMA_VLLM_TENSOR_PARALLEL_SIZE="$VLLM_TP"
  export VLLM_MAX_NUM_SEQS="$VLLM_MAX_NUM_SEQS_ENV"
  export VLLM_DISABLE_CUSTOM_ALL_REDUCE="$VLLM_DISABLE_CUSTOM_ALL_REDUCE_ENV"
  if [[ -n "$VLLM_MAX_MODEL_LEN_ENV" ]]; then
    export VLLM_MAX_MODEL_LEN="$VLLM_MAX_MODEL_LEN_ENV"
  fi
  if [[ "$SMOKE" == "1" ]]; then
    export SMOKE_MODE=1
  fi
  "$@"
)

precreate_parallel_study() {
  echo "[REFORGE][llama] pre-creating shared Optuna study: $STUDY_NAME"
  REFORGE_PARALLEL_STORAGE_URL="$STORAGE_URL" \
  REFORGE_PARALLEL_STUDY_NAME="$STUDY_NAME" \
  run_in_reforge_env "$PYTHON_BIN" - <<'PY'
import os
import optuna

storage_url = os.environ["REFORGE_PARALLEL_STORAGE_URL"]
study_name = os.environ["REFORGE_PARALLEL_STUDY_NAME"]
storage = storage_url
if storage_url.startswith("sqlite"):
    storage = optuna.storages.RDBStorage(
        url=storage_url,
        engine_kwargs={"connect_args": {"timeout": 120}},
    )
optuna.create_study(
    study_name=study_name,
    storage=storage,
    direction="maximize",
    load_if_exists=True,
)
print("study ready")
PY
}

reset_parallel_artifacts() {
  if [[ "$PARALLEL_RESUME" == "1" ]]; then
    echo "[REFORGE][llama] resume mode: keeping sqlite/log/result artifacts."
    return 0
  fi
  echo "[REFORGE][llama] fresh parallel run: removing sqlite/log/result artifacts."
  local sqlite_path
  sqlite_path="$(sqlite_path_from_url "$STORAGE_URL")"
  if [[ -n "$sqlite_path" ]]; then
    rm -f "$sqlite_path"*
  fi
  rm -rf "$WORKER_LOG_DIR"
  rm -f \
    "${OUT_DIR}/best_val_summary.json" \
    "${OUT_DIR}/best_test_summary.json" \
    "${OUT_DIR}/best_test_summary.json.tmp" \
    "${OUT_DIR}/trials.jsonl" \
    "${OUT_DIR}/trial_metrics.jsonl" \
    "${OUT_DIR}/best_test_metrics.jsonl" \
    "${OUT_DIR}/worker_manifest.tsv"
  rm -rf "${OUT_DIR}/workers" "${OUT_DIR}/best_models"
}

launch_parallel_workers() {
  local -a worker_gpus=()
  local old_ifs="$IFS"
  IFS=','
  read -ra worker_gpus <<< "$WORKER_GPU_LIST"
  IFS="$old_ifs"
  if [[ "${#worker_gpus[@]}" -eq 0 ]]; then
    worker_gpus=("$GPU_ID")
  fi

  reset_parallel_artifacts
  mkdir -p "$OUT_DIR" "$RUN_CACHE_ROOT" "$WORKER_LOG_DIR"
  precreate_parallel_study

  local -a pids=()
  local manifest="${OUT_DIR}/worker_manifest.tsv"
  local worker_idx worker_seed gpu delay log worker_out rc fail=0
  printf 'worker\tseed\tgpu\tdelay_sec\toutput_dir\tlog\n' >"$manifest"
  for ((worker_idx = 0; worker_idx < PARALLEL_WORKERS; worker_idx++)); do
    worker_seed="$((SEED + worker_idx))"
    gpu="${worker_gpus[$((worker_idx % ${#worker_gpus[@]}))]}"
    delay="$(awk -v idx="$worker_idx" -v step="$WORKER_START_DELAY_SEC" 'BEGIN { printf "%.3f", idx * step }')"
    log="${WORKER_LOG_DIR}/w${worker_idx}_gpu${gpu}.out"
    worker_out="${OUT_DIR}/workers/w${worker_idx}_gpu${gpu}"
    mkdir -p "$worker_out"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$worker_idx" "$worker_seed" "$gpu" "$delay" "$worker_out" "$log" >>"$manifest"
    {
      echo "[worker:${worker_idx}] [start] seed=${worker_seed} gpu=${gpu} delay=${delay}s $(date -Iseconds)"
      sleep "$delay"
      make_reforge_cmd "$gpu" "$worker_out" \
        --seed "$worker_seed" \
        --storage-url "$STORAGE_URL" \
        --study-name "$STUDY_NAME" \
        --max-global-trials "$TARGET_TRIALS" \
        --final-save-path "${OUT_DIR}/best_models" \
        --load-if-exists \
        --no-reset-study-if-exists
      worker_cmd=("${REFORGE_CMD[@]}")
      printf '[worker:%s] cmd=' "$worker_idx"
      printf ' %q' "${worker_cmd[@]}"
      echo
      REFORGE_LLAMA_RUN_GPU_LIST_OVERRIDE="$gpu" \
      REFORGE_LLAMA_RUN_EVAL_GPU_LIST_OVERRIDE="$gpu" \
      run_in_reforge_env "${worker_cmd[@]}"
      rc=$?
      echo "[worker:${worker_idx}] [exit] gpu=${gpu} rc=${rc} $(date -Iseconds)"
      exit "$rc"
    } >"$log" 2>&1 &
    pids+=("$!")
    echo "[REFORGE][llama] worker ${worker_idx} seed=${worker_seed} gpu=${gpu} delay=${delay}s log=${log}"
  done

  for worker_idx in "${!pids[@]}"; do
    if wait "${pids[$worker_idx]}"; then
      echo "[REFORGE][llama] worker ${worker_idx} done"
    else
      rc=$?
      echo "[REFORGE][llama] worker ${worker_idx} failed rc=${rc}; see ${WORKER_LOG_DIR}/w${worker_idx}_gpu*.out" >&2
      fail=1
    fi
  done
  if (( fail != 0 )); then
    return "$fail"
  fi

  if [[ "$RUN_FINAL_TEST" != "1" ]]; then
    echo "[REFORGE][llama] workers done; final test disabled."
    return 0
  fi

  run_final_test_once
}

run_final_test_once() {
  final_cmd=(
    "$PYTHON_BIN" -m reforge_llama.bo.run_final_test
    --setting "$SETTING"
    --storage-url "$STORAGE_URL"
    --study-name "$STUDY_NAME"
    --max-global-trials "$TARGET_TRIALS"
    --final-save-path "${OUT_DIR}/best_models"
    --gpu-id "$GPU_ID"
    --final-test-gpu-list "$GPU_LIST"
    --final-test-output-json "${OUT_DIR}/best_test_summary.json"
    --final-test-metrics-jsonl "${OUT_DIR}/best_test_metrics.jsonl"
    --seed "$SEED"
  )
  if [[ -n "${REFORGE_LLAMA_FINAL_AFTER_LIVELOCK:-}" ]]; then
    final_cmd+=(--watchdog-state-json "$REFORGE_LLAMA_FINAL_AFTER_LIVELOCK" --final-test-skip-wait-for-running)
  fi
  if [[ "$FINAL_TEST_SKIP_WAIT" == "1" ]]; then
    final_cmd+=(--final-test-skip-wait-for-running)
  fi
  echo "[REFORGE][llama] final-test command:"
  printf ' %q' "${final_cmd[@]}"
  echo
  run_in_reforge_env "${final_cmd[@]}"
}

print_parallel_plan() {
  local -a worker_gpus=()
  local old_ifs="$IFS"
  IFS=','
  read -ra worker_gpus <<< "$WORKER_GPU_LIST"
  IFS="$old_ifs"
  if [[ "${#worker_gpus[@]}" -eq 0 ]]; then
    worker_gpus=("$GPU_ID")
  fi

  echo "[REFORGE][llama] parallel worker plan:"
  local worker_idx worker_seed gpu delay log worker_out
  for ((worker_idx = 0; worker_idx < PARALLEL_WORKERS; worker_idx++)); do
    worker_seed="$((SEED + worker_idx))"
    gpu="${worker_gpus[$((worker_idx % ${#worker_gpus[@]}))]}"
    delay="$(awk -v idx="$worker_idx" -v step="$WORKER_START_DELAY_SEC" 'BEGIN { printf "%.3f", idx * step }')"
    log="${WORKER_LOG_DIR}/w${worker_idx}_gpu${gpu}.out"
    worker_out="${OUT_DIR}/workers/w${worker_idx}_gpu${gpu}"
    make_reforge_cmd "$gpu" "$worker_out" \
      --seed "$worker_seed" \
      --storage-url "$STORAGE_URL" \
      --study-name "$STUDY_NAME" \
      --max-global-trials "$TARGET_TRIALS" \
      --final-save-path "${OUT_DIR}/best_models" \
      --load-if-exists \
      --no-reset-study-if-exists
    worker_cmd=("${REFORGE_CMD[@]}")
    echo "[REFORGE][llama] worker=${worker_idx} seed=${worker_seed} gpu=${gpu} delay=${delay}s output_dir=${worker_out} log=${log}"
    printf '  cmd:'
    printf ' %q' "${worker_cmd[@]}"
    echo
  done
  if [[ "$RUN_FINAL_TEST" == "1" ]]; then
    echo "[REFORGE][llama] final test will run once after all workers exit."
  else
    echo "[REFORGE][llama] final test disabled."
  fi
}

print_resolved
prepare_assisted_grams

if [[ "$DRY_RUN" == "1" ]]; then
  if (( PARALLEL_WORKERS > 1 )); then
    print_parallel_plan
  fi
  echo "[REFORGE][llama] dry-run complete; no files were written and the Python entrypoint was not launched."
  exit 0
fi

if [[ "$SKIP_MODULE_CHECK" == "0" ]]; then
  if ! module_available; then
    echo "[REFORGE][llama] missing Python entrypoint module: $ENTRY_MODULE" >&2
    echo "[REFORGE][llama] provide it under $SRC_ROOT, set --src-root, or pass --module." >&2
    exit 1
  fi
fi
verify_required_assets

run_in_reforge_env "$PYTHON_BIN" "$LLAMA_ROOT/scripts/preflight_eval.py" \
  --base-model "$BASE_MODEL" --output-root "$OUTPUT_ROOT/preflight_eval/$MODEL_KEY" --gpu-id "$GPU_ID"

# Every real public launch is supervised, including one-worker and resume runs.
# The private marker prevents recursion only for this supervisor's direct child.
if [[ "${REFORGE_LLAMA_WATCHDOG_PARENT:-}" != "$PPID" ]]; then
  mkdir -p "${OUT_DIR}/watchdog"
  exec "$PYTHON_BIN" "$LLAMA_ROOT/scripts/bo_watchdog.py" \
    --storage-url "$STORAGE_URL" --study "$STUDY_NAME" --target "$TARGET_TRIALS" \
    --state "${OUT_DIR}/watchdog/state.json" --auto-finalize \
    --window "${REFORGE_LLAMA_WATCHDOG_WINDOW_SEC:-1800}" \
    --interval "${REFORGE_LLAMA_WATCHDOG_INTERVAL_SEC:-600}" \
    -- env REFORGE_LLAMA_WATCHDOG_PARENT="$$" bash "$SCRIPT_DIR/run_reforge.sh" "${ORIGINAL_ARGS[@]}"
fi

if [[ -n "${REFORGE_LLAMA_FINAL_AFTER_LIVELOCK:-}" ]]; then
  [[ "$REFORGE_LLAMA_FINAL_AFTER_LIVELOCK" == "${OUT_DIR}/watchdog/state.json" ]] || exit 2
  echo "[watchdog] BO stopped for livelock; testing best completed trial"
  run_final_test_once
  exit 0
fi

mkdir -p "$OUT_DIR" "$RUN_CACHE_ROOT"
write_resolved_config

echo "[REFORGE][llama] launching run; log=${OUT_DIR}/run.log"
launch_parallel_workers >"${OUT_DIR}/run.log" 2>&1

echo "[REFORGE][llama] finished. See $OUT_DIR"
