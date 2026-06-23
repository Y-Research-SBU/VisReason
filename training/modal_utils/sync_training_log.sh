#!/usr/bin/env bash
set -euo pipefail

VOLUME="${VOLUME:-visreason}"
REMOTE_LOG="${REMOTE_LOG:-/Exp/logs/train-sft-7b-lora-baseline-two-epochs-modal.log}"
LOCAL_DIR="${LOCAL_DIR:-/path/to/visreason/Exp/logs_modal}"
INTERVAL_SECONDS="${INTERVAL_SECONDS:-60}"

mkdir -p "$LOCAL_DIR"

echo "Syncing modal volume ${VOLUME}:${REMOTE_LOG}"
echo "Local directory: ${LOCAL_DIR}"
echo "Interval: ${INTERVAL_SECONDS}s"

while true; do
  timestamp="$(date '+%Y-%m-%d %H:%M:%S')"
  if conda run -n zimage modal volume get --force "$VOLUME" "$REMOTE_LOG" "$LOCAL_DIR/" >/tmp/modal_log_sync.out 2>/tmp/modal_log_sync.err; then
    echo "[$timestamp] synced"
  else
    echo "[$timestamp] sync failed; training may not have created the log yet"
    sed -n '1,3p' /tmp/modal_log_sync.err || true
  fi
  sleep "$INTERVAL_SECONDS"
done
