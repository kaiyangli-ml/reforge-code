#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

CONFIG="configs/vit_b_32/8tasks/free_ta.yaml"
ASSET_ROOT="${REFORGE_ASSET_ROOT:-$ROOT/assets}"
FROM_LEGACY=""
COPY_MODE=0
NO_HF=0
NO_GDRIVE=0
PYTHON_BIN="${PYTHON_BIN:-python}"
LEGACY_ENV_VALUE="${REFORGE_LEGACY_SOURCE_ROOT:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --asset-root)
      ASSET_ROOT="$2"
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
    --no-hf)
      NO_HF=1
      shift
      ;;
    --no-gdrive)
      NO_GDRIVE=1
      shift
      ;;
    -h|--help)
      cat <<'USAGE'
Usage:
  bash scripts/setup/download_assets.sh [--asset-root ./assets] [--from-legacy /path/to/iso-merging] [--copy]

On the development server, --from-legacy stages symlinks from the existing
experiment repository into ./assets. Outside the development server, the script
fetches the requested REFORGE anchor from Hugging Face and the public TSV
checkpoints from Google Drive, then builds the release asset layout.
USAGE
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if "$PYTHON_BIN" scripts/setup/verify_assets.py --config "$CONFIG" --asset-root "$ASSET_ROOT"; then
  exit 0
fi

if [[ -z "$FROM_LEGACY" && -n "$LEGACY_ENV_VALUE" && -d "$LEGACY_ENV_VALUE" ]]; then
  FROM_LEGACY="$LEGACY_ENV_VALUE"
fi

if [[ -n "$FROM_LEGACY" && -d "$FROM_LEGACY" ]]; then
  ARGS=(--config "$CONFIG" --asset-root "$ASSET_ROOT")
  ARGS+=(--from-legacy "$FROM_LEGACY")
  if [[ "$COPY_MODE" == "1" ]]; then
    ARGS+=(--copy)
  fi
  "$PYTHON_BIN" scripts/setup/stage_assets.py "${ARGS[@]}" || true
fi

if "$PYTHON_BIN" scripts/setup/verify_assets.py --config "$CONFIG" --asset-root "$ASSET_ROOT"; then
  exit 0
fi

if [[ "$NO_HF" == "0" ]]; then
  HF_ARGS=(--config "$CONFIG" --asset-root "$ASSET_ROOT" --labels anchor,zeroshot)
  if [[ "$COPY_MODE" == "1" ]]; then
    HF_ARGS+=(--copy)
  fi
  "$PYTHON_BIN" scripts/setup/download_hf_assets.py "${HF_ARGS[@]}" || true
fi

if [[ "$NO_GDRIVE" == "0" ]]; then
  "$PYTHON_BIN" scripts/setup/download_tsv_checkpoints.py --config "$CONFIG" --asset-root "$ASSET_ROOT" || true
  STAGE_ARGS=(--config "$CONFIG" --asset-root "$ASSET_ROOT" --from-checkpoints)
  if [[ "$COPY_MODE" == "1" ]]; then
    STAGE_ARGS+=(--copy)
  fi
  "$PYTHON_BIN" scripts/setup/stage_assets.py "${STAGE_ARGS[@]}" || true
fi

"$PYTHON_BIN" scripts/setup/verify_assets.py --config "$CONFIG" --asset-root "$ASSET_ROOT" --show-legacy-hints
