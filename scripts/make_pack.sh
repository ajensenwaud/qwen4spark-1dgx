#!/usr/bin/env bash
# Make the pack start.sh serves, from public checkpoints, in Docker; no GPU needed. Steps, each skipped when its
# output exists:
#   1. the BF16 source (Qwen/Qwen4-35B-A3B) and the TFQ5 expert files of the #6286 Ultra pack, at pinned revisions;
#   2. two MLX copies of the source with mlx-vlm: 4-bit/32 (the dense layers) and 8-bit/32 (the n-gram table);
#   3. tools/pack/assemble.py: TFQ5 experts, 4-bit dense with PACK_BF16 groups and the routers in BF16 from the source,
#      the layer-mixing matrices (PACK_MLX8) and the n-gram table at 8-bit, and the BF16 MTP head, into MODEL_DIR.
#      Expert files are linked, not copied.
# Disk: about 67 GB source, 34 GB + 60 GB MLX copies, 22 GB experts, 29 GB pack. The MLX copies can go afterwards.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh
EXPERTS_DIR="${EXPERTS_DIR:-$MODELS_ROOT/Qwen4-35B-A3B-TFQ-Ultra}"
MLX4="${MLX4:-$MODELS_ROOT/Qwen4-35B-A3B-MLX-4bit-g32}"
MLX8="${MLX8:-$MODELS_ROOT/Qwen4-35B-A3B-MLX-8bit-g32}"
# The 242 layer-mixing matrices of the 81 hyper-connection blocks at 8-bit/32 rather than PACK_BF16's BF16: +6 % decode
# for no measurable loss (results/hc-quant). hc_norm and the MTP head's blocks stay BF16.
PACK_MLX8="${PACK_MLX8:-.input_mix_weight_,.block_inject_weight}"

# 1. checkpoints
[[ -f "$SRC_DIR/model.safetensors.index.json" ]] || scripts/fetch_hf_pinned.sh "$SRC_REPO" "$SRC_REV" "$SRC_DIR"
[[ -f "$EXPERTS_DIR/moe_L39.tffp5" ]] || INCLUDE='^(moe_L[0-9]+\.tffp5|pw_v5_tables\.bin|config\.json)$' \
  scripts/fetch_hf_pinned.sh "$EXPERTS_REPO" "$EXPERTS_REV" "$EXPERTS_DIR"

# 2. MLX copies
if ! docker image inspect "$MLX_IMAGE" >/dev/null 2>&1; then
  log "building $MLX_IMAGE"
  docker build -q -t "$MLX_IMAGE" -f docker/Dockerfile.mlx docker >/dev/null
fi
mlx() {   # bits, out dir
  [[ -f "$2/model.safetensors.index.json" ]] && return 0
  log "MLX $1-bit/32 copy into $2"
  docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$SRC_DIR:/src:ro" \
    -v "$(dirname "$2"):/out" --entrypoint python "$MLX_IMAGE" -m mlx_vlm.convert --hf-path /src \
    --mlx-path "/out/$(basename "$2")" -q --q-bits "$1" --q-group-size 32 --trust-remote-code
}
mlx 4 "$MLX4"
mlx 8 "$MLX8"

# 3. the pack
log "assembling $MODEL_DIR"
python3 tools/pack/assemble.py --source "$SRC_DIR" --dense "$MLX4" --ple "$MLX8" --experts "$EXPERTS_DIR" \
  --out "$MODEL_DIR" --bf16 "$PACK_BF16" --mlx8 "$PACK_MLX8"
log "pack ready in $MODEL_DIR: then ./start.sh"
