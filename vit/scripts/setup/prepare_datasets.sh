#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

CONFIG="configs/vit_b_32/8tasks/free_ta.yaml"
DATA_ROOT="${REFORGE_DATA_ROOT:-$ROOT/datasets}"
FROM_LEGACY=""
COPY_MODE=0
SKIP_PUBLIC_DOWNLOAD=0
PYTHON_BIN="${PYTHON_BIN:-python}"
LEGACY_ENV_VALUE="${REFORGE_LEGACY_SOURCE_ROOT:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --data-root)
      DATA_ROOT="$2"
      shift 2
      ;;
    --from-legacy)
      FROM_LEGACY="$2"
      shift 2
      ;;
    --copy)
      COPY_MODE=1
      shift
      ;;
    --skip-public-download)
      SKIP_PUBLIC_DOWNLOAD=1
      shift
      ;;
    -h|--help)
      cat <<'USAGE'
Usage:
  bash scripts/setup/prepare_datasets.sh [--data-root ./datasets] [--from-legacy /path/to/datasets] [--copy]

Prepare datasets for the 8-, 14-, and 20-task suites. Reuse an existing
dataset directory or download public datasets and build the required layout.

Options:
  --skip-public-download     Only verify/stage local datasets; do not download public data.
USAGE
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if "$PYTHON_BIN" scripts/setup/verify_datasets.py --config "$CONFIG" --data-root "$DATA_ROOT"; then
  exit 0
fi

if [[ -z "$FROM_LEGACY" && -n "$LEGACY_ENV_VALUE" && -d "$LEGACY_ENV_VALUE/datasets" ]]; then
  FROM_LEGACY="$LEGACY_ENV_VALUE/datasets"
fi

if [[ -n "$FROM_LEGACY" && -d "$FROM_LEGACY" ]]; then
  ARGS=(--config "$CONFIG" --data-root "$DATA_ROOT" --from-legacy "$FROM_LEGACY")
  if [[ "$COPY_MODE" == "1" ]]; then
    ARGS+=(--copy)
  fi
  "$PYTHON_BIN" scripts/setup/stage_datasets.py "${ARGS[@]}" || true
fi

if "$PYTHON_BIN" scripts/setup/verify_datasets.py --config "$CONFIG" --data-root "$DATA_ROOT"; then
  exit 0
fi

if [[ "$SKIP_PUBLIC_DOWNLOAD" != "1" ]]; then
  "$PYTHON_BIN" scripts/setup/prepare_public_datasets.py --config "$CONFIG" --data-root "$DATA_ROOT"
fi

"$PYTHON_BIN" scripts/setup/verify_datasets.py --config "$CONFIG" --data-root "$DATA_ROOT"
