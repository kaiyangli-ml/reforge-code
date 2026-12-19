#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
ROOT_DIR="${REFORGE_LLAMA_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

export REFORGE_LLAMA_ROOT="${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

exec python -m reforge_llama.setup.download_assets "$@"
