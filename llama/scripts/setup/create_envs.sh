#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
ROOT_DIR="${REFORGE_LLAMA_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
CONDA_BIN="${CONDA_BIN:-conda}"
RECREATE=0
INSTALL_EVAL_DEPS=1
DRY_RUN=0

usage() {
  cat <<USAGE
Usage:
  bash scripts/setup/create_envs.sh [--recreate] [--no-install-eval-deps] [--dry-run]

Creates the three isolated environments used by the Llama release:
  reforge-llama-merge
  reforge-llama-lm-eval
  reforge-llama-safety-code-eval
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --recreate)
      RECREATE=1
      shift
      ;;
    --no-install-eval-deps)
      INSTALL_EVAL_DEPS=0
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

run_cmd() {
  echo "+ $*"
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  "$@"
}

env_exists() {
  "$CONDA_BIN" env list | awk '{print $1}' | grep -Fxq "$1"
}

create_or_update() {
  local name="$1"
  local file="$2"
  if [[ "${RECREATE}" == "1" ]] && env_exists "$name"; then
    run_cmd "$CONDA_BIN" env remove -n "$name" -y
  fi
  if env_exists "$name"; then
    run_cmd "$CONDA_BIN" env update -n "$name" -f "$file" --prune
  else
    run_cmd "$CONDA_BIN" env create -f "$file"
  fi
}

create_or_update reforge-llama-merge "${ROOT_DIR}/environment.yml"
create_or_update reforge-llama-lm-eval "${ROOT_DIR}/environments/lm_eval.yml"
create_or_update reforge-llama-safety-code-eval "${ROOT_DIR}/environments/safety_code_eval.yml"

if [[ "${INSTALL_EVAL_DEPS}" == "1" ]]; then
  run_cmd "$CONDA_BIN" run -n reforge-llama-lm-eval bash "${ROOT_DIR}/scripts/setup/install_eval_deps.sh" --role lm_eval
  run_cmd "$CONDA_BIN" run -n reforge-llama-safety-code-eval bash "${ROOT_DIR}/scripts/setup/install_eval_deps.sh" --role safety_code_eval
fi

cat <<'INFO'
Environment setup finished. For full runs, export:
  REFORGE_LLAMA_EVAL_PYTHON=$(conda run -n reforge-llama-lm-eval python -c 'import sys; print(sys.executable)')
  REFORGE_LLAMA_CODE_EVAL_PYTHON=$(conda run -n reforge-llama-lm-eval python -c 'import sys; print(sys.executable)')
  REFORGE_LLAMA_SAFETY_EVAL_PYTHON=$(conda run -n reforge-llama-safety-code-eval python -c 'import sys; print(sys.executable)')
  REFORGE_LLAMA_LM_EVAL_BIN=$(dirname "$REFORGE_LLAMA_EVAL_PYTHON")/lm_eval
INFO
