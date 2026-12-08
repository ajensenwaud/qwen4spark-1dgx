#!/usr/bin/env bash
# Start Qwen4-35B-A3B on this Spark; the API serves on :$PORT.
# SHAPE=long (the default) gives one stream of 1M tokens; SHAPE=agents gives eight streams of 128K.
# ./start.sh restart bounces the server. DRY_RUN=1 prints the docker command and starts nothing.
set -euo pipefail
cd "$(dirname "$0")"
source scripts/config.sh
[[ -n "${PARALLEL:-}" && -n "${CONTEXT:-}" ]] || die "SHAPE=$SHAPE: use long or agents"

serve_cmd() {
  local serve="serve /model --name $SERVED_NAME --host $HOST --port $PORT --context $CONTEXT --parallel $PARALLEL"
  local drafter=""
  case "$DRAFTER" in
    1) ;;
    dflash2) serve+=" --drafter /drafter"; drafter="-v $DFLASH2_DIR:/drafter:ro" ;;
    *) serve+=" --no-drafts" ;;
  esac
  [[ "$VISION" == 1 ]] && serve+=" --vision"
  echo "docker run -d --name $CONTAINER --gpus all --network host --ipc host" \
       "-e TENSORFOLD_MEMORY_RESERVE_GIB=$RESERVE_GIB -e TF_FLASHNEXT_DRAFTS=$DRAFTS -e TF_FLASHNEXT_DRAFTS_GREEDY=$DRAFTS" \
       "-e TF_FLASHNEXT_TABLE_WARM=$TABLE_WARM -e TF_CUDA_TFQ5_MOE_GU_SPLIT=$GU_SPLIT" \
       "-e TF_CUDA_TFQ5_MOE_SHARED=$SHARED_MOE -e TF_FLASHNEXT_TFQ5_MMA=$PROMPT_MMA" \
       "${CHUNK_SOLO:+-e TF_FLASHNEXT_CHUNK_SOLO=$CHUNK_SOLO}" \
       "-v $MODEL_DIR:/model:ro $drafter -v $TF_DIR/zig-out:/tf:ro" \
       "--entrypoint /tf/native/bin/tensorfold-native $IMAGE $serve"
}

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  serve_cmd
  exit 0
fi

take_lock() {   # refuse a busy machine, else write the serve's lock
  local f avail
  mkdir -p "$(dirname "$HOME/$GPU_LOCK")"
  for f in "$HOME/$GPU_LOCK"*; do
    [[ -e "$f" ]] && { echo "locked by $f: $(cat "$f")"; return 1; }
  done
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "the GPU is in use"; return 1; }
  avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  (( avail >= MIN_FREE_GIB )) || { echo "only $avail GiB of memory available, $MIN_FREE_GIB needed"; return 1; }
  ( set -o noclobber; echo "serve qwen4spark $(date -Is)" > "$HOME/$GPU_LOCK" ) 2>/dev/null || { echo "lost the lock race"; return 1; }
}

[[ "${1:-}" == restart ]] && ./stop.sh
[[ -x "$TF_DIR/zig-out/native/bin/tensorfold-native" ]] || die "no build in $TF_DIR: run scripts/prepare.sh"
[[ -f "$MODEL_DIR/config.json" ]] || die "no pack in $MODEL_DIR: run scripts/make_pack.sh"
if [[ "$VISION" == 1 ]] && ! ls "$TF_DIR"/zig-out/native/lib/libtfvideo* >/dev/null 2>&1; then
  log "VISION=1 without the video decoder: images only (VISION=1 scripts/prepare.sh builds it)"
fi
if [[ "$DRAFTER" == dflash2 && ! -f "$DFLASH2_DIR/model.safetensors" ]]; then
  log "fetching $DFLASH2_REPO at ${DFLASH2_REV:0:8} into $DFLASH2_DIR (no licence on the Hub: for your own use)"
  scripts/fetch_hf_pinned.sh "$DFLASH2_REPO" "$DFLASH2_REV" "$DFLASH2_DIR" | tail -1 || die "the DFlash2 drafter did not download"
fi
# TensorFold main reads the tokenizer and chat template from the pack's root; packs made before 8 Dec hold them in
# tokenizer-compat/ only, so link them there
for f in tokenizer.json chat_template.jinja; do
  [[ -e "$MODEL_DIR/$f" ]] || ln -s "tokenizer-compat/$f" "$MODEL_DIR/$f" || die "cannot link $f into $MODEL_DIR"
done
msg=$(take_lock) || die "$msg"
# Cached files count against the engine's GPU memory budget on GB10: with tens of GB of checkpoints in page cache a 1M
# window is refused although the memory is there. Drop the cached pages of every model folder first (no root needed).
python3 - "$MODELS_ROOT" <<'PY'
import os, sys
for d, _, fs in os.walk(sys.argv[1]):
    for f in fs:
        try:
            fd = os.open(os.path.join(d, f), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass
PY

log "starting ($SHAPE: $PARALLEL x $CONTEXT tokens, drafter $DRAFTER at depth $DRAFTS)"
# shellcheck disable=SC2046
$(serve_cmd) >/dev/null || { rm -f "$HOME/$GPU_LOCK"; die "did not start: ./stop.sh"; }
log "loading: docker logs -f $CONTAINER"
probe=$([[ "$HOST" == 0.0.0.0 ]] && echo 127.0.0.1 || echo "$HOST")   # where the server listens
for _ in $(seq 1 360); do
  if curl -fsS "http://$probe:$PORT/v1/models" >/dev/null 2>&1; then
    log "warming up"
    curl -fsS -m 900 "http://$probe:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
      -d "{\"model\":\"$SERVED_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"max_tokens\":16,\"temperature\":0}" \
      -o /dev/null || die "warm-up request failed: docker logs $CONTAINER"
    log "serving $SERVED_NAME at http://$(hostname):$PORT/v1 ($PARALLEL x $CONTEXT tokens)"
    exit 0
  fi
  docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null | grep -q true || {
    docker logs --tail 30 "$CONTAINER"; die "the server exited: ./stop.sh saves its log"; }
  sleep 5
done
die "not up after 30 min: docker logs $CONTAINER"
