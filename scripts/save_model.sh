#!/usr/bin/env bash
# save_model.sh
# Simple helper to timestamp and copy a model checkpoint into saved_models/
# Usage:
#   ./scripts/save_model.sh path/to/checkpoint.pt "optional-run-name"

set -euo pipefail

MODEL_PATH="${1:-}"
RUN_NAME="${2:-run}"

if [ -z "$MODEL_PATH" ]; then
  echo "Usage: $0 path/to/checkpoint.pt [run-name]"
  exit 1
fi

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
DEST_DIR="saved_models"
mkdir -p "$DEST_DIR"

BASENAME=$(basename "$MODEL_PATH")
DEST_PATH="${DEST_DIR}/${RUN_NAME}_${TIMESTAMP}_${BASENAME}"

cp "$MODEL_PATH" "$DEST_PATH"
echo "Copied $MODEL_PATH -> $DEST_PATH"
