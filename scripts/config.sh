#!/usr/bin/env bash
# Qwen4Spark: Qwen4-35B-A3B on one DGX Spark via TensorFold. Shared settings; override any in scripts/local.sh
# (gitignored).
# shellcheck disable=SC2034

# --- checkpoints ---------------------------------------------------------------------------------------------------
SRC_REPO="Qwen/Qwen4-35B-A3B"                 # BF16, the source of our TFQ pack
SRC_REV="c06f0c19d9411aba77f8d5948f69ae825c7161cb"
MODELS_ROOT="${MODELS_ROOT:-$HOME/models}"
SRC_DIR="${SRC_DIR:-$MODELS_ROOT/Qwen4-35B-A3B}"
MODEL_DIR="${MODEL_DIR:-$MODELS_ROOT/Qwen4Spark-35B-A3B-TFQ}"   # the pack start.sh serves (scripts/make_pack.sh)
# DRAFTER=dflash2 only: RadixArk's DFlash2 drafter, fetched from the Hub at this revision on the first such start. Its
# repo has no licence, so this recipe never ships or mirrors it.
DFLASH2_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
DFLASH2_REV="cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
DFLASH2_DIR="${DFLASH2_DIR:-$MODELS_ROOT/Qwen4-35B-A3B-Dflash2}"
# The routed experts: TFQ5 4.5 bpw from the #6286 Ultra pack (only its moe_L*.tffp5 and pw_v5_tables.bin are used).
EXPERTS_REPO="aakaashj/Qwen4-35B-A3B-TFQ-Ultra"
EXPERTS_REV="4671d4bc01d8e734cea07942a40304162449a367"
# Dense layers at MLX 4-bit/32, except these, which stay BF16 from the source: the residual-stream mixers carry most
# of the 4-bit loss, and the embeddings and shared experts cost no decode time in BF16.
PACK_BF16="embed_tokens,shared_expert.,_hyper_connection,hyper_connection_mixer"
MLX_IMAGE="${MLX_IMAGE:-qwen4spark-mlx:bb22412}"  # docker/Dockerfile.mlx: the MLX copies the pack takes its dense layers from
SERVED_NAME="${SERVED_NAME:-Qwen4-35B-A3B}"

# --- engine --------------------------------------------------------------------------------------------------------
# The Flash Next CUDA path at the 35B shape (TensorFold #6337) with its embedded MTP drafter (kortexa-ai/TensorFold#1),
# built for the 35B kernels. patches-zig/ lets that build load TFQ packs. Neither PR is in a release yet.
TF_REPO="https://github.com/kortexa-ai/TensorFold"
TF_COMMIT="${TF_COMMIT:-239f1cc891f779a075f7b43118fae14c55407156}"   # kortexa-ai/TensorFold#1, 4 Dec
ZIG_TREE="${ZIG_TREE:-180db2cfec59a164cca792f810595e1375a2aad1}"                        # TF_COMMIT + patches-zig/ (git tree hash; prepare.sh checks it when set)
TF_DIR="${TF_DIR:-$HOME/qwen4spark/tensorfold}" # the patched tree and its build (zig-out/)

# --- images --------------------------------------------------------------------------------------------------------
# CUDA 13.3 base: Mia's GLM-5.3 TensorFold image (NVIDIA PyTorch 26.07), pinned by digest, plus Zig 0.17.0.
BASE_IMAGE="${BASE_IMAGE:-ghcr.io/miaai-lab/glm-5.3-flash-exl3-2x-dgx-sparks-tensorfold@sha256:14f15591eae5d6a540f09218d3852068962fe5381371bbfefe0e9194cd834529}"
IMAGE="${IMAGE:-qwen4spark-zig:0.17.0}"         # docker/Dockerfile.build: builds the engine and runs it
CONTAINER="${CONTAINER:-qwen4spark}"

# --- serving -------------------------------------------------------------------------------------------------------
PORT="${PORT:-8888}"
HOST="${HOST:-0.0.0.0}"                       # the API's listen address; 127.0.0.1 keeps it on this machine
SHAPE="${SHAPE:-long}"                        # long: 1 stream at 1M; agents: 8 streams at 128K
case "$SHAPE" in
  long)   PARALLEL="${PARALLEL:-1}"; CONTEXT="${CONTEXT:-1048576}" ;;
  agents) PARALLEL="${PARALLEL:-8}"; CONTEXT="${CONTEXT:-131072}" ;;
esac
DRAFTER="${DRAFTER:-1}"                       # 1: the checkpoint's MTP head; dflash2: RadixArk's DFlash2 on one stream,
                                              # the MTP head past one stream and for tool calls; 0: none
DRAFTS="${DRAFTS:-2}"                         # MTP depth: tokens drafted a round
TABLE_WARM="${TABLE_WARM:-1}"                 # 1: read the n-gram table into the page cache once the memory budget is
                                              # read
CHUNK_SOLO="${CHUNK_SOLO:-}"                  # prompt rows a pass while no other stream decodes; empty: the engine's
                                              # default (8192 at SHAPE=long); 16384 costs 3-5 GiB for no gain
VISION="${VISION:-0}"                         # images and video: not served by the 35B build yet
RESERVE_GIB="${RESERVE_GIB:-8}"               # memory left free for the OS; the rest after weights and streams is prompt cache
MIN_FREE_GIB="${MIN_FREE_GIB:-100}"           # start.sh refuses a machine with less memory available than this
GPU_LOCK="${GPU_LOCK:-qwen4spark/gpu.lock}"   # under $HOME; start.sh writes "serve qwen4spark" there

[[ -f "$(dirname "${BASH_SOURCE[0]}")/local.sh" ]] && source "$(dirname "${BASH_SOURCE[0]}")/local.sh"

log() { printf '[%s] %s\n' "$(basename "$0")" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }
