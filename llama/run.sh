#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
model="${1:-}"
case "$model" in llama32_3b|llama31_8b) shift ;; *) echo "Model must be llama32_3b or llama31_8b" >&2; exit 2 ;; esac
exec bash "$ROOT/scripts/${model}/run_reforge.sh" "$@"
