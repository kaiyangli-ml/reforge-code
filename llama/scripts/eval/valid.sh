#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

exec "${REFORGE_LLAMA_EVAL_PYTHON:-python}" -m reforge_llama.eval.runner valid "$@"
