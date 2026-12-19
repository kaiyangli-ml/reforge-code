#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
exec bash "$ROOT/scripts/vit_l_14/run_reforge_anchor.sh" --task-suite 20tasks --method assisted --anchor pretrained "$@"
