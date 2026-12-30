#!/usr/bin/env bash
# Configure DVC Google Drive remote for Group 13 (macOS / Linux).
# Usage:
#   bash scripts/setup_dvc_remote.sh <GDRIVE_FOLDER_ID> [SERVICE_ACCOUNT_JSON_PATH]
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: bash scripts/setup_dvc_remote.sh <GDRIVE_FOLDER_ID> [SERVICE_ACCOUNT_JSON_PATH]"
  exit 1
fi

FOLDER_ID="$1"
SA_JSON="${2:-}"

DVC_BIN="dvc"
if [ -x ".venv/bin/dvc" ]; then
  DVC_BIN=".venv/bin/dvc"
fi

echo "[DVC] Adding Google Drive remote 'gdrive' -> gdrive://${FOLDER_ID}"
"$DVC_BIN" remote add -f -d gdrive "gdrive://${FOLDER_ID}"
"$DVC_BIN" remote modify gdrive gdrive_acknowledge_abuse true

if [ -n "$SA_JSON" ]; then
  echo "[DVC] Configuring local Service Account authentication from ${SA_JSON} (.dvc/config.local)"
  "$DVC_BIN" remote modify gdrive gdrive_use_service_account true
  "$DVC_BIN" remote modify --local gdrive gdrive_service_account_json_file_path "$SA_JSON"
fi

echo "[DVC] Current remotes:"
"$DVC_BIN" remote list
echo "[DVC] Next steps:"
echo "  1. Track ONNX weight if present: ${DVC_BIN} add models/visobert_onnx/model_int8.onnx"
echo "  2. Push data & artifacts:        ${DVC_BIN} push -r gdrive"
echo "  3. Teammates sync with:          ${DVC_BIN} pull -r gdrive"
