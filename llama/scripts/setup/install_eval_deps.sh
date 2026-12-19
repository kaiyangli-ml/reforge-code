#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
ROOT_DIR="${REFORGE_LLAMA_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

DRY_RUN="${DRY_RUN:-0}"
ROLE="${REFORGE_LLAMA_EVAL_ROLE:-lm_eval}"
INSTALL_LM_EVAL=""
INSTALL_BIGCODE=""
INSTALL_SAFETY_EVAL=""
INSTALL_EVOEVAL=""

LM_EVAL_SPEC="${LM_EVAL_SPEC:-lm_eval==0.4.11}"
BIGCODE_SPEC="${BIGCODE_SPEC:-git+https://github.com/bigcode-project/bigcode-evaluation-harness.git}"
EVOEVAL_SPEC="${EVOEVAL_SPEC:-git+https://github.com/evo-eval/evoeval.git}"
SAFETY_EVAL_REPO="${SAFETY_EVAL_REPO:-https://github.com/nouhadziri/safety-eval-fork.git}"
THIRD_PARTY_CACHE="${REFORGE_LLAMA_THIRD_PARTY_CACHE:-${ROOT_DIR}/artifacts/cache/third_party}"
SAFETY_EVAL_DIR="${REFORGE_LLAMA_SAFETY_EVAL_ROOT:-${THIRD_PARTY_CACHE}/safety-eval-fork}"

usage() {
  cat <<USAGE
Usage:
  bash scripts/setup/install_eval_deps.sh [--role lm_eval|safety_code_eval|all]

Environment overrides:
  DRY_RUN=1
  LM_EVAL_SPEC=...
  BIGCODE_SPEC=...
  EVOEVAL_SPEC=...
  SAFETY_EVAL_REPO=...
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --role)
      if [[ -z "${2:-}" ]]; then
        echo "--role requires a value" >&2
        exit 2
      fi
      ROLE="${2:-}"
      shift 2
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

case "$ROLE" in
  lm_eval)
    INSTALL_LM_EVAL=1
    INSTALL_BIGCODE=0
    INSTALL_SAFETY_EVAL=0
    INSTALL_EVOEVAL=0
    ;;
  safety_code_eval)
    INSTALL_LM_EVAL=0
    INSTALL_BIGCODE=1
    INSTALL_SAFETY_EVAL=1
    INSTALL_EVOEVAL=1
    ;;
  all)
    INSTALL_LM_EVAL=1
    INSTALL_BIGCODE=1
    INSTALL_SAFETY_EVAL=1
    INSTALL_EVOEVAL=1
    ;;
  *)
    echo "unsupported role: ${ROLE}" >&2
    usage >&2
    exit 2
    ;;
esac

run_cmd() {
  echo "+ $*"
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  "$@"
}

if ! command -v python >/dev/null 2>&1; then
  echo "python not found in PATH. Activate the target eval environment first."
  exit 1
fi

echo "Installing eval deps for role=${ROLE}"
run_cmd python -m pip install --upgrade pip wheel
run_cmd python -m pip install 'setuptools<70'

if [[ "${INSTALL_LM_EVAL}" == "1" ]]; then
  run_cmd python -m pip install "${LM_EVAL_SPEC}"
  run_cmd python -m pip install 'peft==0.13.2'
fi

if [[ "${INSTALL_BIGCODE}" == "1" ]]; then
  run_cmd python -m pip install "${BIGCODE_SPEC}"
fi

if [[ "${INSTALL_EVOEVAL}" == "1" ]]; then
  run_cmd python -m pip install "${EVOEVAL_SPEC}"
fi

if [[ "${INSTALL_SAFETY_EVAL}" == "1" ]]; then
  run_cmd python -m pip install 'peft==0.11.1'
  if [[ ! -d "${SAFETY_EVAL_DIR}/.git" ]]; then
    run_cmd mkdir -p "$(dirname "${SAFETY_EVAL_DIR}")"
    run_cmd git clone "${SAFETY_EVAL_REPO}" "${SAFETY_EVAL_DIR}"
  fi
  run_cmd python -m pip install -r "${SAFETY_EVAL_DIR}/requirements.txt"
  run_cmd python -m pip install -e "${SAFETY_EVAL_DIR}"
  run_cmd env PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}" python -m reforge_llama.eval.safety_assets --root "${ROOT_DIR}" --safety-eval-root "${SAFETY_EVAL_DIR}"
else
  echo "Skipping safety-eval-fork install. Use --role safety_code_eval to clone/install it into artifacts/cache."
fi

echo "Eval dependency setup finished."
echo "REFORGE_LLAMA_SAFETY_EVAL_ROOT=${SAFETY_EVAL_DIR}"
