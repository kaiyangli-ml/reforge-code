#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
exec bash "$ROOT/scripts/llama32_3b/run_reforge.sh" --suite 5tasks --setting reforge_assisted --method pretrained "$@"
