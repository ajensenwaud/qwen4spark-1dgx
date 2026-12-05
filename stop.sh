#!/usr/bin/env bash
# Stop the server: save its log to logs/, remove the container and drop the serve's GPU lock.
set -euo pipefail
cd "$(dirname "$0")"
source scripts/config.sh

mkdir -p logs   # the server's per-request lines (speed, prompt cache, drafting) go with the container
ts=$(date +%Y%m%d-%H%M%S)
docker logs "$CONTAINER" > "logs/$CONTAINER-$ts.log" 2>&1 || true
docker rm -f "$CONTAINER" >/dev/null 2>&1 && log "stopped" || true
f=$HOME/$GPU_LOCK
if grep -qs "^serve qwen4spark" "$f"; then rm -f "$f"; fi
log "log in logs/$CONTAINER-$ts.log"
