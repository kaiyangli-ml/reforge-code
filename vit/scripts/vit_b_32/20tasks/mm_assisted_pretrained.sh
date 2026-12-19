#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
exec bash "$ROOT/scripts/vit_b_32/run_reforge_anchor.sh" --task-suite 20tasks --method assisted --anchor pretrained "$@"
