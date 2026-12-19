#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

MODEL_NAME="${REFORGE_MODEL:-ViT-B-32}"
TASK_SUITE=""
METHOD=""
ANCHOR=""
SEED="0"
CALIBRATION_SEED="${REFORGE_CALIBRATION_SEED:-0}"
DRY_RUN=0
SMOKE=0
SKIP_SETUP=0
TARGET_TRIALS=""
SHOT="${REFORGE_ASSISTED_SHOT:-128}"
SHOT_SET=0
DATA_ROOT="${REFORGE_DATA_ROOT:-$ROOT/datasets}"
ASSET_ROOT="${REFORGE_ASSET_ROOT:-$ROOT/assets}"
OUTPUT_ROOT="${REFORGE_OUTPUT_ROOT:-$ROOT/outputs}"
CACHE_ROOT="${REFORGE_CACHE_ROOT:-$ROOT/artifacts/cache}"
LEGACY_ROOT="${REFORGE_LEGACY_SOURCE_ROOT:-}"
PYTHON_BIN="${PYTHON_BIN:-}"
EVAL_BATCH_SIZE="${REFORGE_EVAL_BATCH_SIZE:-1024}"
MIN_EVAL_BATCH_SIZE="${REFORGE_MIN_EVAL_BATCH_SIZE:-32}"
VAL_CACHE_DEVICE="${REFORGE_VAL_CACHE_DEVICE:-auto}"
TEST_CACHE_DEVICE="${REFORGE_TEST_CACHE_DEVICE:-cpu}"
ACT_BATCH_SIZE="${REFORGE_ACT_BATCH_SIZE:-64}"
ACT_NUM_WORKERS="${REFORGE_ACT_NUM_WORKERS:-6}"
ACT_SIGMA_DTYPE="${REFORGE_ACT_SIGMA_DTYPE:-fp32}"
GAMMA_MIX="${REFORGE_GAMMA_MIX:-0.0}"
OPTIMIZE_GAMMA="${REFORGE_OPTIMIZE_GAMMA:-0}"
PROGRESS_POLL_SEC="${REFORGE_PROGRESS_POLL_SEC:-10}"
PROGRESS_HEARTBEAT_SEC="${REFORGE_PROGRESS_HEARTBEAT_SEC:-60}"
PROGRESS_WIDTH="${REFORGE_PROGRESS_WIDTH:-30}"
NOFILE_LIMIT="${REFORGE_NOFILE_LIMIT:-65535}"

if [[ -n "$NOFILE_LIMIT" ]]; then
  if ulimit -n "$NOFILE_LIMIT" 2>/dev/null; then
    :
  else
    echo "[REFORGE] warning: could not raise open-file limit to $NOFILE_LIMIT; current limit is $(ulimit -n)." >&2
  fi
fi

progress_bar() {
  local current="$1"
  local total="$2"
  local label="$3"
  local percent=0
  local filled=0
  local empty=0
  if [[ "$current" -gt "$total" ]]; then
    current="$total"
  fi
  if [[ "$total" -gt 0 ]]; then
    percent=$(( current * 100 / total ))
    filled=$(( current * PROGRESS_WIDTH / total ))
  fi
  if [[ "$filled" -gt "$PROGRESS_WIDTH" ]]; then
    filled="$PROGRESS_WIDTH"
  fi
  empty=$(( PROGRESS_WIDTH - filled ))
  local fill empty_fill
  fill="$(printf '%*s' "$filled" '' | tr ' ' '#')"
  empty_fill="$(printf '%*s' "$empty" '' | tr ' ' '-')"
  printf '[REFORGE] [%s%s] %3d%%  %s\n' "$fill" "$empty_fill" "$percent" "$label"
}

print_stage() {
  local current="$1"
  local total="$2"
  local title="$3"
  local detail="$4"
  progress_bar "$current" "$total" "stage $current/$total: $title"
  printf '[REFORGE] %s\n' "$detail"
}

count_unique_cache_datasets() {
  local log_file="$1"
  local label="$2"
  awk -v label="$label" '
    $0 ~ "^\\[" label "\\] building " { print $4 }
    $0 ~ "^\\[" label "\\] loading cached tensors for " { print $7 }
  ' "$log_file" | sort -u | wc -l | tr -d ' '
}

count_finished_trials() {
  local log_file="$1"
  local target="$2"
  awk -v target="$target" '
    /Trial [0-9]+ finished with value:/ { count++ }
    /\[Study\] target already satisfied:/ { satisfied=1 }
    END {
      if (satisfied && target > count) {
        print target
      } else {
        print count + 0
      }
    }
  ' "$log_file"
}

count_final_eval_datasets() {
  local log_file="$1"
  awk '/^Done evaluating on / { print $4 }' "$log_file" | sort -u | wc -l | tr -d ' '
}

format_elapsed() {
  local seconds="$1"
  printf '%02d:%02d:%02d' "$((seconds / 3600))" "$(((seconds / 60) % 60))" "$((seconds % 60))"
}

model_key_for() {
  case "$1" in
    ViT-B-32) echo "vit_b_32" ;;
    ViT-L-14) echo "vit_l_14" ;;
    *)
      echo "[REFORGE] unsupported model: $1" >&2
      return 2
      ;;
  esac
}

monitor_run_progress() {
  local run_pid="$1"
  local log_file="$2"
  local target_trials="$3"
  local num_datasets="$4"
  local total=$(( num_datasets + target_trials + num_datasets + num_datasets ))
  local last_key=""
  local last_print_at=0
  local started_at
  started_at="$(date +%s)"

  printf '[REFORGE] Progress while the experiment runs:\n'
  printf '[REFORGE]   Val Cache: feature tensors for validation/search.\n'
  printf '[REFORGE]   BO Trials: Bayesian search over REFORGE hyperparameters.\n'
  printf '[REFORGE]   Test Cache: feature tensors for final test evaluation.\n'
  printf '[REFORGE]   Final Eval: per-dataset test accuracy with the best parameters.\n'

  while kill -0 "$run_pid" 2>/dev/null; do
    sleep "$PROGRESS_POLL_SEC"
    if [[ ! -f "$log_file" ]]; then
      continue
    fi

    local val_count trial_count test_count eval_count current elapsed message key now
    val_count="$(count_unique_cache_datasets "$log_file" "Val Cache")"
    trial_count="$(count_finished_trials "$log_file" "$target_trials")"
    test_count="$(count_unique_cache_datasets "$log_file" "Test Cache")"
    eval_count="$(count_final_eval_datasets "$log_file")"

    if [[ "$trial_count" -gt "$target_trials" ]]; then
      trial_count="$target_trials"
    fi
    current=$(( val_count + trial_count + test_count + eval_count ))
    now="$(date +%s)"
    elapsed="$(format_elapsed "$(( now - started_at ))")"
    message="run: val cache ${val_count}/${num_datasets} | BO ${trial_count}/${target_trials} | test cache ${test_count}/${num_datasets} | final eval ${eval_count}/${num_datasets} | elapsed ${elapsed}"
    key="${val_count}|${trial_count}|${test_count}|${eval_count}"

    if [[ "$key" != "$last_key" || $(( now - last_print_at )) -ge "$PROGRESS_HEARTBEAT_SEC" ]]; then
      progress_bar "$current" "$total" "$message"
      last_key="$key"
      last_print_at="$now"
    fi
  done
}

usage() {
  cat <<'USAGE'
Usage:
  bash scripts/vit_b_32/run_reforge_anchor.sh --task-suite 8tasks --method free --anchor iso_cts [options]

Options:
  --model ViT-B-32|ViT-L-14
  --task-suite 8tasks|14tasks|20tasks
  --method free|assisted
  --anchor pretrained|ta|ties|tsv|iso_cts|iso-cts|regmean|wudi
  --seed N
  --data-root PATH
  --asset-root PATH
  --output-root PATH
  --legacy-source-root PATH   Development compatibility asset/data source.
  --target-trials N
  --shot N                    Assisted examples per task. Default: 128.
  --dry-run                   Verify setup and print the command only.
  --smoke                     Run a tiny smoke search.
  --skip-setup                Skip automatic asset/dataset staging.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL_NAME="$2"
      shift 2
      ;;
    --task-suite)
      TASK_SUITE="$2"
      shift 2
      ;;
    --method)
      METHOD="$2"
      shift 2
      ;;
    --anchor)
      ANCHOR="$2"
      shift 2
      ;;
    --seed)
      SEED="$2"
      shift 2
      ;;
    --data-root)
      DATA_ROOT="$2"
      shift 2
      ;;
    --asset-root)
      ASSET_ROOT="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --legacy-source-root)
      LEGACY_ROOT="$2"
      shift 2
      ;;
    --target-trials|--target-complete-trials)
      TARGET_TRIALS="$2"
      shift 2
      ;;
    --shot)
      SHOT="$2"
      SHOT_SET=1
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
    --skip-setup)
      SKIP_SETUP=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$TASK_SUITE" || -z "$METHOD" || -z "$ANCHOR" ]]; then
  echo "[REFORGE] --task-suite, --method, and --anchor are required." >&2
  usage >&2
  exit 2
fi

MODEL_KEY="$(model_key_for "$MODEL_NAME")"

ANCHOR="${ANCHOR//-/_}"
case "$ANCHOR" in
  pretrained|ta|ties|tsv|iso_cts|regmean|wudi) ;;
  *)
    echo "[REFORGE] unsupported anchor: $ANCHOR" >&2
    exit 2
    ;;
esac

case "$TASK_SUITE" in
  8tasks)
    TASK_COUNT=8
    DATASETS="Cars,DTD,EuroSAT,GTSRB,MNIST,RESISC45,SVHN,SUN397"
    ;;
  14tasks)
    TASK_COUNT=14
    DATASETS="Cars,DTD,EuroSAT,GTSRB,MNIST,RESISC45,SVHN,SUN397,STL10,OxfordIIITPet,Flowers102,CIFAR100,PCAM,FER2013"
    ;;
  20tasks)
    TASK_COUNT=20
    DATASETS="Cars,DTD,EuroSAT,GTSRB,MNIST,RESISC45,SVHN,SUN397,STL10,OxfordIIITPet,Flowers102,CIFAR100,PCAM,FER2013,CIFAR10,Food101,FashionMNIST,RenderedSST2,EMNIST,KMNIST"
    ;;
  *)
    echo "[REFORGE] unsupported task suite: $TASK_SUITE" >&2
    exit 2
    ;;
esac

case "$METHOD" in
  free)
    METHOD_PUBLIC="reforge_free"
    METHOD_INTERNAL="bo_datafree"
    CONFIG="configs/${MODEL_KEY}/${TASK_SUITE}/free_${ANCHOR}.yaml"
    LOCAL_SCRIPT="$ROOT/scripts/bo/bo_optimize_iso_c_anchor_datafree.py"
    RUNNER_BASENAME="bo_optimize_iso_c_anchor_datafree.py"
    CONFIG_METHOD_PREFIX="free"
    ;;
  assisted)
    METHOD_PUBLIC="reforge_assisted"
    METHOD_INTERNAL="bo_assisted"
    CONFIG="configs/${MODEL_KEY}/${TASK_SUITE}/assisted_${ANCHOR}.yaml"
    LOCAL_SCRIPT="$ROOT/scripts/bo/bo_optimize_iso_c_anchor_assisted.py"
    RUNNER_BASENAME="bo_optimize_iso_c_anchor_assisted.py"
    CONFIG_METHOD_PREFIX="assisted"
    ;;
  *)
    echo "[REFORGE] unsupported method: $METHOD" >&2
    exit 2
    ;;
esac

if [[ ! -f "$CONFIG" ]]; then
  echo "[REFORGE] missing config: $CONFIG" >&2
  exit 1
fi

if [[ -z "$PYTHON_BIN" ]]; then
  PYTHON_BIN="python"
fi

if [[ "$SMOKE" == "1" && -z "$TARGET_TRIALS" ]]; then
  TARGET_TRIALS="1"
fi
if [[ "$METHOD" == "assisted" && "$SMOKE" == "1" && "$SHOT_SET" == "0" && "${REFORGE_ASSISTED_SHOT:-}" == "" && "$SHOT" == "128" ]]; then
  SHOT="${REFORGE_SMOKE_ASSISTED_SHOT:-4}"
fi
if [[ "$METHOD" == "assisted" && "$SMOKE" == "1" && "${REFORGE_ACT_SIGMA_DTYPE:-}" == "" ]]; then
  ACT_SIGMA_DTYPE="${REFORGE_SMOKE_ACT_SIGMA_DTYPE:-fp16}"
fi
if [[ -z "$TARGET_TRIALS" ]]; then
  TARGET_TRIALS="200"
fi

export REFORGE_DATA_ROOT="$DATA_ROOT"
export REFORGE_ASSET_ROOT="$ASSET_ROOT"
export REFORGE_OUTPUT_ROOT="$OUTPUT_ROOT"

if [[ "$ANCHOR" == "pretrained" ]]; then
  ANCHOR_PATH="pretrained"
  ANCHOR_LOAD_MODE="zero"
else
  ANCHOR_PATH="$ASSET_ROOT/${MODEL_NAME}/${TASK_SUITE}/anchors/${ANCHOR}_anchor_state_dict.pt"
  ANCHOR_LOAD_MODE="state_dict"
fi

MODEL_LOCATION="$ASSET_ROOT/checkpoints"
VAL_CACHE_DIR="$CACHE_ROOT/${MODEL_KEY}/iso_val_tensors"
TEST_CACHE_DIR="$CACHE_ROOT/${MODEL_KEY}/iso_test_tensors_bf16"
ASSISTED_RUN_NAME=""
ASSISTED_CACHE_NAME=""
if [[ "$METHOD" == "assisted" ]]; then
  if [[ "$SHOT" == "128" ]]; then
    ASSISTED_RUN_NAME="reforge_assisted_${ANCHOR}"
    ASSISTED_CACHE_NAME="true_input_v2_reforge_assisted_seed${CALIBRATION_SEED}"
  else
    ASSISTED_RUN_NAME="reforge_assisted_${SHOT}shot_${ANCHOR}"
    ASSISTED_CACHE_NAME="true_input_v2_reforge_assisted_${SHOT}shot_seed${CALIBRATION_SEED}"
  fi
fi
SIGMA_CACHE_DIR="$CACHE_ROOT/activations/${MODEL_NAME}/${TASK_SUITE}/${ASSISTED_CACHE_NAME}"
SIGMA_CACHE_PATH="$SIGMA_CACHE_DIR/sigma_cache.pt"
SIGMA_MANIFEST_PATH="$SIGMA_CACHE_DIR/sample_manifest.json"
OUT_SUFFIX=""
if [[ "$SMOKE" == "1" ]]; then
  OUT_SUFFIX="_smoke"
fi
if [[ "$METHOD" == "assisted" ]]; then
  OUT_DIR="$OUTPUT_ROOT/${MODEL_KEY}/${TASK_SUITE}/${ASSISTED_RUN_NAME}/seed${SEED}${OUT_SUFFIX}"
else
  OUT_DIR="$OUTPUT_ROOT/${MODEL_KEY}/${TASK_SUITE}/reforge_free_${ANCHOR}/seed${SEED}${OUT_SUFFIX}"
fi

TOTAL_STAGES=8
if [[ "$METHOD" == "assisted" ]]; then
  TOTAL_STAGES=9
fi

print_stage 1 "$TOTAL_STAGES" "configure paths" "Reading options and resolving repository, data, asset, cache, and output roots."
echo "[REFORGE] root=$ROOT"
echo "[REFORGE] config=$CONFIG"
echo "[REFORGE] model=$MODEL_NAME"
echo "[REFORGE] task_suite=$TASK_SUITE"
echo "[REFORGE] method=$METHOD_PUBLIC"
echo "[REFORGE] anchor=$ANCHOR"
echo "[REFORGE] data_root=$DATA_ROOT"
echo "[REFORGE] asset_root=$ASSET_ROOT"
echo "[REFORGE] output_dir=$OUT_DIR"
echo "[REFORGE] cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-0}"
if [[ "$METHOD" == "assisted" ]]; then
  echo "[REFORGE] shot=$SHOT"
  echo "[REFORGE] sigma_cache=$SIGMA_CACHE_PATH"
fi

NEXT_STAGE=6
if [[ "$DRY_RUN" != "1" ]]; then
if [[ "$SKIP_SETUP" == "0" ]]; then
  print_stage 2 "$TOTAL_STAGES" "prepare assets" "Checking/downloading anchor, zero-shot checkpoint, TSV finetuned checkpoints, and heads."
  ASSET_SETUP_ARGS=(--config "$CONFIG" --asset-root "$ASSET_ROOT")
  if [[ -n "$LEGACY_ROOT" ]]; then
    ASSET_SETUP_ARGS+=(--from-legacy "$LEGACY_ROOT")
  fi
  bash scripts/setup/download_assets.sh "${ASSET_SETUP_ARGS[@]}"

  print_stage 3 "$TOTAL_STAGES" "prepare datasets" "Checking local data, staging when available, otherwise downloading public datasets and materializing the required layout."
  DATA_SETUP_ARGS=(--config "$CONFIG" --data-root "$DATA_ROOT")
  if [[ -n "$LEGACY_ROOT" ]]; then
    DATA_SETUP_ARGS+=(--from-legacy "$LEGACY_ROOT/datasets")
  fi
  bash scripts/setup/prepare_datasets.sh "${DATA_SETUP_ARGS[@]}"
else
  print_stage 2 "$TOTAL_STAGES" "skip setup" "Skipping automatic asset and dataset staging because --skip-setup was passed."
  print_stage 3 "$TOTAL_STAGES" "skip setup" "The script will still verify required asset and dataset paths before launch."
fi

print_stage 4 "$TOTAL_STAGES" "verify assets" "Failing early if any required model asset is missing."
"$PYTHON_BIN" scripts/setup/verify_assets.py --config "$CONFIG" --asset-root "$ASSET_ROOT" --show-legacy-hints

print_stage 5 "$TOTAL_STAGES" "verify datasets" "Failing early if any required dataset layout or public fallback is unavailable."
"$PYTHON_BIN" scripts/setup/verify_datasets.py --config "$CONFIG" --data-root "$DATA_ROOT"

NEXT_STAGE=6
if [[ "$METHOD" == "assisted" ]]; then
  print_stage "$NEXT_STAGE" "$TOTAL_STAGES" "prepare assisted activations" "Building or reusing the assisted activation covariance cache from fixed-seed training samples."
  "$PYTHON_BIN" scripts/setup/prepare_assisted_activations.py \
    --model "$MODEL_NAME" \
    --datasets "$DATASETS" \
    --data-location "$DATA_ROOT" \
    --model-location "$MODEL_LOCATION" \
    --shot "$SHOT" \
    --seed "$CALIBRATION_SEED" \
    --batch-size "$ACT_BATCH_SIZE" \
    --num-workers "$ACT_NUM_WORKERS" \
    --sigma-dtype "$ACT_SIGMA_DTYPE" \
    --sigma-cache-path "$SIGMA_CACHE_PATH" \
    --manifest-path "$SIGMA_MANIFEST_PATH"
  NEXT_STAGE=$(( NEXT_STAGE + 1 ))
fi

fi

print_stage "$NEXT_STAGE" "$TOTAL_STAGES" "resolve runner" "Selecting the local REFORGE compatibility runner."
RUNNER_ROOT="$ROOT"
RUNNER_SCRIPT="$LOCAL_SCRIPT"
if [[ ! -f "$RUNNER_SCRIPT" && -n "$LEGACY_ROOT" ]]; then
  RUNNER_ROOT="$LEGACY_ROOT"
  RUNNER_SCRIPT="$LEGACY_ROOT/scripts/bo/$RUNNER_BASENAME"
fi
if [[ ! -f "$RUNNER_SCRIPT" ]]; then
  echo "[REFORGE] Missing compatibility runner." >&2
  echo "[REFORGE] Expected local runner at: $LOCAL_SCRIPT" >&2
  echo "[REFORGE] Or set REFORGE_LEGACY_SOURCE_ROOT to a checkout containing scripts/bo/$RUNNER_BASENAME." >&2
  exit 1
fi
NEXT_STAGE=$(( NEXT_STAGE + 1 ))

if [[ "$DRY_RUN" != "1" ]]; then
mkdir -p "$OUT_DIR"

print_stage "$NEXT_STAGE" "$TOTAL_STAGES" "write resolved config" "Saving the exact command configuration for reproducibility."
"$PYTHON_BIN" - "$OUT_DIR/config.resolved.json" <<PY
import json, os, sys
payload = {
    "config": "$CONFIG",
    "method": "$METHOD_PUBLIC",
    "internal_method": "$METHOD_INTERNAL",
    "anchor": "$ANCHOR",
    "model": "$MODEL_NAME",
    "task_suite": "$TASK_SUITE",
    "task_count": int("$TASK_COUNT"),
    "datasets": "$DATASETS".split(","),
    "seed": int("$SEED"),
    "target_complete_trials": int("$TARGET_TRIALS"),
    "eval_batch_size": int("$EVAL_BATCH_SIZE"),
    "min_eval_batch_size": int("$MIN_EVAL_BATCH_SIZE"),
    "val_cache_device": "$VAL_CACHE_DEVICE",
    "test_cache_device": "$TEST_CACHE_DEVICE",
    "data_root": "$DATA_ROOT",
    "asset_root": "$ASSET_ROOT",
    "output_dir": "$OUT_DIR",
    "anchor_path": "$ANCHOR_PATH",
    "anchor_load_mode": "$ANCHOR_LOAD_MODE",
    "model_location": "$MODEL_LOCATION",
    "runner_root": "$RUNNER_ROOT",
    "runner_script": "$RUNNER_SCRIPT",
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
}
if "$METHOD" == "assisted":
    payload.update({
        "shot": int("$SHOT"),
        "calibration_seed": int("$CALIBRATION_SEED"),
        "activation_schema": "true_projection_input_v2",
        "gamma_mix": float("$GAMMA_MIX"),
        "optimize_gamma": "$OPTIMIZE_GAMMA".lower() in {"1", "true", "yes", "on"},
        "activation_batch_size": int("$ACT_BATCH_SIZE"),
        "activation_num_workers": int("$ACT_NUM_WORKERS"),
        "activation_sigma_dtype": "$ACT_SIGMA_DTYPE",
        "sigma_cache_path": "$SIGMA_CACHE_PATH",
        "sigma_manifest_path": "$SIGMA_MANIFEST_PATH",
    })
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
PY
NEXT_STAGE=$(( NEXT_STAGE + 1 ))

fi

CMD=(
  "$PYTHON_BIN" "$RUNNER_SCRIPT"
  --model "$MODEL_NAME"
  --datasets "$DATASETS"
  --data-location "$DATA_ROOT"
  --model-location "$MODEL_LOCATION"
  --seed "$SEED"
  --anchor-path "$ANCHOR_PATH"
  --anchor-load-mode "$ANCHOR_LOAD_MODE"
  --target-complete-trials "$TARGET_TRIALS"
  --hard-cap-trial-id 5000
  --eval-batch-size "$EVAL_BATCH_SIZE"
  --min-eval-batch-size "$MIN_EVAL_BATCH_SIZE"
  --eval-autocast auto
  --val-cache-dir "$VAL_CACHE_DIR"
  --test-cache-dir "$TEST_CACHE_DIR"
  --val-cache-device "$VAL_CACHE_DEVICE"
  --test-cache-device "$TEST_CACHE_DEVICE"
  --param-mode segmented15
)

if [[ "$METHOD" == "assisted" ]]; then
  CMD+=(
    --sigma-cache-path "$SIGMA_CACHE_PATH"
    --shot "$SHOT"
    --gamma-mix "$GAMMA_MIX"
  )
  case "${OPTIMIZE_GAMMA,,}" in
    1|true|yes|on)
      CMD+=(--optimize-gamma)
      ;;
  esac
fi

echo "[REFORGE] command:"
printf ' %q' "${CMD[@]}"
echo

if [[ "$DRY_RUN" == "1" ]]; then
  print_stage "$TOTAL_STAGES" "$TOTAL_STAGES" "dry run complete" "Command resolved only; assets and data will be checked on a real run."
  echo "[REFORGE] dry-run complete."
  exit 0
fi

print_stage "$TOTAL_STAGES" "$TOTAL_STAGES" "run REFORGE search and final eval" "Launching the experiment. Detailed logs are written to $OUT_DIR/run.log."
echo "[REFORGE] launching run; log=$OUT_DIR/run.log"
: >"$OUT_DIR/run.log"
(
  cd "$RUNNER_ROOT"
  export STUDY_OUTPUT_DIR="$OUT_DIR"
  export BO_TARGET_COMPLETE_TRIALS="$TARGET_TRIALS"
  export PARAM_MODE="segmented15"
  export GAMMA_MIX="$GAMMA_MIX"
  export OPTIMIZE_GAMMA="$OPTIMIZE_GAMMA"
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
  "${CMD[@]}"
) >"$OUT_DIR/run.log" 2>&1 &
RUN_PID=$!
monitor_run_progress "$RUN_PID" "$OUT_DIR/run.log" "$TARGET_TRIALS" "$TASK_COUNT"

set +e
wait "$RUN_PID"
run_status=$?
set -e

if [[ "$run_status" -ne 0 ]]; then
  echo "[REFORGE] run failed with exit code $run_status. Last log lines:"
  tail -n 80 "$OUT_DIR/run.log" || true
  exit "$run_status"
fi

progress_bar 1 1 "run complete: outputs written to $OUT_DIR"
echo "[REFORGE] finished. See $OUT_DIR"
