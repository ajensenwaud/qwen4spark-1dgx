#!/usr/bin/env bash
# One-time, no GPU needed. Builds the engine image, checks out TensorFold at the pinned commit, merges the pinned pull
# request and applies patches-zig/ on a fresh branch, and compiles the server for GB10 (sm_121) with the Qwen4 35B
# kernels inside that image. VISION=1 also builds the video decoder (FFmpeg's source is fetched once). Nothing is
# installed on the host. The pack is separate: scripts/make_pack.sh. BUILD_LIMITS (e.g. "--cpus 8 --memory 24g") caps the compile container.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh
RECIPE=$PWD

# 1. the image
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  log "building $IMAGE"
  docker build -q -t "$IMAGE" --build-arg BASE_IMAGE="$BASE_IMAGE" -f docker/Dockerfile.build docker >/dev/null
fi

# 2. the source: TensorFold at the pinned commit, the pull request merged and the patches on a fresh branch
[[ -d "$TF_DIR/.git" ]] || git clone -q "$TF_REPO" "$TF_DIR"
cd "$TF_DIR"
git cat-file -e "$TF_COMMIT^{commit}" 2>/dev/null || git fetch -q "$TF_REPO" "$TF_COMMIT"
git checkout -q -f -B qwen4spark "$TF_COMMIT"
if [[ -n "${TF_MERGE:-}" ]]; then
  pr=${TF_MERGE%%:*} head=${TF_MERGE#*:}
  git cat-file -e "$head^{commit}" 2>/dev/null || git fetch -q "$TF_REPO" "$head" 2>/dev/null ||
    git fetch -q "$TF_REPO" "refs/pull/$pr/head"
  git cat-file -e "$head^{commit}" 2>/dev/null || die "#$pr head ${head:0:9} is not on $TF_REPO any more"
  log "merging #$pr (${head:0:9}) onto TensorFold ${TF_COMMIT:0:8}"
  attrs=$(git rev-parse --git-path info/attributes)
  mkdir -p "$(dirname "$attrs")" && echo "CHANGELOG.md merge=union" > "$attrs"   # keep both sides' release notes
  git -c user.name=recipe -c user.email=recipe@localhost merge -q --no-ff --no-edit "$head" ||
    { git merge --abort; die "#$pr did not merge"; }
fi
shopt -s nullglob
patches=("$RECIPE"/patches-zig/*.patch)
if (( ${#patches[@]} )); then
  log "applying ${#patches[@]} patches to TensorFold ${TF_COMMIT:0:8}"
  git -c user.name=recipe -c user.email=recipe@localhost am -q "${patches[@]}" \
    || { git am --abort; die "patches-zig/ did not apply"; }
fi
tree=$(git rev-parse 'HEAD^{tree}')   # the tree, not the commit: git am stamps its own dates
[[ -z "$ZIG_TREE" || "$tree" == "$ZIG_TREE" ]] || die "patched tree $tree is not the pinned $ZIG_TREE"
log "patched tree $tree"

# 3. compile the server (native/bin/tensorfold-native)
log "compiling (a first build takes a while)"
rm -rf zig-out
# shellcheck disable=SC2086
docker run --rm ${BUILD_LIMITS:-} --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-cache-global -v "$TF_DIR:/work" -w /work --entrypoint bash "$IMAGE" -c '
    set -e
    NVCC=$(command -v nvcc)
    zig build native -Dnvcc="$NVCC" -Dsm=121 -Dflashnext-qwen4-moe=true -Doptimize=ReleaseFast --prefix /work/zig-out'
[[ -x zig-out/native/bin/tensorfold-native ]] || die "build incomplete: no zig-out/native/bin/tensorfold-native"

# 4. VISION=1: the video decoder (libtfvideo over FFmpeg 9.0.2, decoders only), beside the server
if [[ "$VISION" == 1 ]]; then
  ff=$TF_DIR/.ffmpeg
  if [[ ! -f "$ff/lib/libavcodec.a" ]]; then
    mkdir -p "$ff/src"
    [[ -f "$ff/src/ffmpeg-9.0.2.tar.xz" ]] || curl -sSfL -o "$ff/src/ffmpeg-9.0.2.tar.xz" https://ffmpeg.org/releases/ffmpeg-9.0.2.tar.xz
    log "building FFmpeg for the video decoder"
    # shellcheck disable=SC2086
    docker run --rm ${BUILD_LIMITS:-} --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$TF_DIR:/work" -w /work \
      --entrypoint bash "$IMAGE" -c 'bash tools/zig/build_ffmpeg.sh /work/.ffmpeg /work/.ffmpeg/src' >/dev/null
  fi
  # shellcheck disable=SC2086
  docker run --rm ${BUILD_LIMITS:-} --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e ZIG_GLOBAL_CACHE_DIR=/work/.zig-cache-global -v "$TF_DIR:/work" -w /work --entrypoint bash "$IMAGE" -c \
    'zig build video -Dffmpeg=/work/.ffmpeg --prefix /work/zig-out'
  ls zig-out/native/lib/libtfvideo* >/dev/null 2>&1 || die "build incomplete: no libtfvideo in zig-out/native/lib"
fi
log "built tree $tree in $TF_DIR/zig-out: then ./start.sh"
