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
# DRAFTER=dflash2 only: RadixArk's DFlash2 drafter (Apache-2.0), fetched from the Hub at this revision on the first
# such start. The weights equal cb9d9b2's; this revision adds the licence.
DFLASH2_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
DFLASH2_REV="e2d573467f835d61d460885e34eb2b0fdd52f187"
DFLASH2_DIR="${DFLASH2_DIR:-$MODELS_ROOT/Qwen4-35B-A3B-Dflash2}"
# The routed experts: TFQ5 4.5 bpw from the #6286 Ultra pack (only its moe_L*.tffp5 and pw_v5_tables.bin are used).
EXPERTS_REPO="aakaashj/Qwen4-35B-A3B-TFQ-Ultra"
EXPERTS_REV="4671d4bc01d8e734cea07942a40304162449a367"
# Dense layers at MLX 4-bit/32, except these, which stay BF16 from the source: the residual-stream mixers carry most
# of the 4-bit loss (make_pack.sh takes their layer-mixing matrices at 8-bit), and the embeddings and shared experts
# cost no decode time in BF16.
PACK_BF16="embed_tokens,shared_expert.,_hyper_connection,hyper_connection_mixer"
MLX_IMAGE="${MLX_IMAGE:-qwen4spark-mlx:bb22412}"  # docker/Dockerfile.mlx: the MLX copies the pack takes its dense layers from
SERVED_NAME="${SERVED_NAME:-Qwen4-35B-A3B}"

# --- engine --------------------------------------------------------------------------------------------------------
# TensorFold main with the Flash Next CUDA stack for Qwen4-35B-A3B (TensorFold #6281), none of it on main yet: #6737
# (the 35B shape, with #6727) merged from its pull request, then patches-zig/: #6544 (MTP drafter) and #6590 (images and
# video) carried onto main, the TFQ pack admission, the TFQ5 gate/up split, the exact TFQ5 prompt kernels, the
# DFlash2 drafter (DRAFTER=dflash2), the shared expert inside the TFQ5 MoE launches, block selection over a cluster of
# CTAs past 128K, and the opt-in TFQ5 tensor-core prompt kernels (PROMPT_MMA).
TF_REPO="https://github.com/ashhart/TensorFold"
TF_COMMIT="${TF_COMMIT:-ebde15d1a062fd8ee7669f5c12d4120f17df2d09}"   # main, 8 Dec 02:32 UTC
TF_MERGE="${TF_MERGE:-6737:3716cd127926b1395f6b0faf3921d3f9b40c196f}"  # PR:head merged onto TF_COMMIT first
ZIG_TREE="${ZIG_TREE:-4bf37ca15f87a8443b9fb5d8bdf6e866e445ab7b}"                     # TF_COMMIT + TF_MERGE + patches-zig/ (git tree hash; prepare.sh checks it when set)
TF_DIR="${TF_DIR:-$HOME/qwen4spark/tensorfold-main}" # the patched tree and its build (zig-out/)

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
TABLE_WARM="${TABLE_WARM:-1}"                 # 1: read the n-gram table into the page cache once the weights are in
GU_SPLIT="${GU_SPLIT:-1}"                     # 1: split the experts' gate/up over more blocks at one row (+10-14 % plain)
SHARED_MOE="${SHARED_MOE:-1}"                 # 1: the shared expert inside the routed experts' launches (+4-5 % plain)
PROMPT_MMA="${PROMPT_MMA:-0}"                 # 1: tensor-core MoE for prompt reading (~1.55x); replies may differ
                                              # between a resumed and a fresh request
CHUNK_SOLO="${CHUNK_SOLO:-}"                  # prompt rows a pass while no other stream decodes; empty: the engine's
                                              # default (8192 at SHAPE=long); 16384 costs 3-5 GiB for no gain
VISION="${VISION:-0}"                         # 1: images and video (run scripts/prepare.sh with VISION=1 first for video)
RESERVE_GIB="${RESERVE_GIB:-8}"               # memory left free for the OS; the rest after weights and streams is prompt cache
MIN_FREE_GIB="${MIN_FREE_GIB:-100}"           # start.sh refuses a machine with less memory available than this
GPU_LOCK="${GPU_LOCK:-qwen4spark/gpu.lock}"   # under $HOME; start.sh writes "serve qwen4spark" there

[[ -f "$(dirname "${BASH_SOURCE[0]}")/local.sh" ]] && source "$(dirname "${BASH_SOURCE[0]}")/local.sh"

log() { printf '[%s] %s\n' "$(basename "$0")" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }
