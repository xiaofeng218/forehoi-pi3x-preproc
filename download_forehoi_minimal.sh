#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO_ID="${REPO_ID:-YuantaoChen/ForeHOI}"
HF_MAX_WORKERS="${HF_MAX_WORKERS:-4}"
HF_RETRY_MAX_ATTEMPTS="${HF_RETRY_MAX_ATTEMPTS:-5}"
HF_RETRY_SLEEP_SECONDS="${HF_RETRY_SLEEP_SECONDS:-10}"
HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-120}"
HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-600}"
OBJAVERSE_DIR="${OBJAVERSE_DIR:-$ROOT_DIR/objaverse_assets}"
FAILED_UIDS_JSON="${FAILED_UIDS_JSON:-$ROOT_DIR/objaverse_failed_uids.json}"
FAILED_UIDS_TXT="${FAILED_UIDS_TXT:-$ROOT_DIR/objaverse_failed_uids.txt}"
ONLY_UIDS_TXT="${ONLY_UIDS_TXT:-}"
OBJAVERSE_MAX_RETRIES="${OBJAVERSE_MAX_RETRIES:-5}"
OBJAVERSE_RETRY_SLEEP_SECONDS="${OBJAVERSE_RETRY_SLEEP_SECONDS:-5}"

if ! command -v hf >/dev/null 2>&1; then
  echo "Missing dependency: hf CLI. Install with: pip install -U huggingface_hub" >&2
  exit 1
fi

if ! command -v python >/dev/null 2>&1; then
  echo "Missing dependency: python" >&2
  exit 1
fi

mkdir -p "$OBJAVERSE_DIR"

# echo "Downloading minimal ForeHOI shard files with hf CLI..."
# hf_attempt=1
# while true; do
#   if hf download "$REPO_ID" \
#     --repo-type dataset \
#     --include "graspxl_renders/**/metadata.npy" \
#     --include "graspxl_renders/**/object_mesh.obj" \
#     --include "graspxl_renders/**/transforms.json" \
#     --exclude "graspxl_renders/**/data.tar" \
#     --local-dir "$ROOT_DIR" \
#     --max-workers "$HF_MAX_WORKERS"; then
#     break
#   fi

#   if [[ "$hf_attempt" -ge "$HF_RETRY_MAX_ATTEMPTS" ]]; then
#     echo "hf download failed after $HF_RETRY_MAX_ATTEMPTS attempts." >&2
#     exit 1
#   fi

#   echo "Retrying hf download after failure ($hf_attempt/$HF_RETRY_MAX_ATTEMPTS) in ${HF_RETRY_SLEEP_SECONDS}s..." >&2
#   hf_attempt=$((hf_attempt + 1))
#   sleep "$HF_RETRY_SLEEP_SECONDS"
# done

echo "Downloading Objaverse assets for downloaded shards..."
cmd=(
  python "$ROOT_DIR/download_forehoi_minimal.py"
  --root-dir "$ROOT_DIR"
  --repo-id "$REPO_ID"
  --skip-forehoi
  --failed-uids-json "$FAILED_UIDS_JSON"
  --failed-uids-txt "$FAILED_UIDS_TXT"
  --objaverse-max-retries "$OBJAVERSE_MAX_RETRIES"
  --objaverse-retry-sleep-seconds "$OBJAVERSE_RETRY_SLEEP_SECONDS"
)
if [[ -n "$ONLY_UIDS_TXT" ]]; then
  cmd+=(--only-uids-txt "$ONLY_UIDS_TXT")
fi
"${cmd[@]}"
