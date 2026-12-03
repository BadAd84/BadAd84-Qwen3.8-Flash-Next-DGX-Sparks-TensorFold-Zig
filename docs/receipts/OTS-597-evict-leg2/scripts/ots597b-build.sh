#!/usr/bin/env bash
# ots597b-build.sh - CPU-only image build for OTS-597: pristine b25ea98de + patches/main-b25ea98de-r5-dev (40 patches,
# incl. this branch's 0052-evict-counter) at branch head 7e4f662d539a14057d019be5881f1a29af4d298e. Same shape as
# ots609-build.sh (recipe no-op patch, -Dnvcc fatbins embedded, zig build fatbins install native), serving stays up.
set -euo pipefail
B=$HOME/work/ots597b
TARBALL=$B/in/ots597b-7e4f662.tar.gz
TAG=tensorfold-qwen38:ots597b-evict
source "$HOME/work/norecipe/scripts/config.sh"
BASEIMG=${BASEIMG:-tensorfold-qwen38:zmerge8-kfix-e5139fcd8c6101c7}
JOBS=${JOBS:-12}
mkdir -p "$B/dockertmp" "$B/log"
export DOCKER_TMPDIR="$B/dockertmp"
( cd "$B/in" && sha256sum -c ots597b-7e4f662.sha256 )
ctx=$B/ctx; rm -rf "$ctx"; mkdir -p "$ctx/recipe"
cp "$HOME"/work/norecipe/patches/*.patch "$ctx/recipe/"
tar -xzf "$TARBALL" -C "$ctx" --one-top-level=tree
[ -f "$ctx/tree/build.zig" ] || { echo "tree/build.zig missing" >&2; exit 3; }
grep -rq credited_victims "$ctx/tree/zig/src" && grep -rq 'evictions_by_policy' "$ctx/tree/zig/src" || { echo "0052 counter not in the tree" >&2; exit 4; }
cat > "$B/Dockerfile" <<'DOCKERFILE'
ARG BASE_IMAGE
ARG BASEIMG
FROM ${BASE_IMAGE} AS build
ARG ZIG_VERSION
ARG ZIG_SHA256
RUN curl -fsSL -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz
COPY tree /tensorfold
COPY recipe /opt/tf-patches
ARG JOBS
RUN cd /tensorfold && for p in /opt/tf-patches/*.patch; do echo "recipe patch $p"; git apply "$p" || exit 1; done
RUN cd /tensorfold && find zig -type f -print0 | sort -z | xargs -0 sha256sum > /source-manifest.txt && \
    echo "ZIGTREE $(sha256sum < /source-manifest.txt | cut -d' ' -f1) files $(wc -l < /source-manifest.txt)"
RUN cd /tensorfold && /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast --prefix /opt/tensorfold \
      -j"${JOBS}" fatbins install native && test -x /opt/tensorfold/native/bin/tensorfold-native && \
    echo "BINARY_SHA256 $(sha256sum /opt/tensorfold/native/bin/tensorfold-native | cut -d' ' -f1) FATBINS_SHA256 $(cd /opt/tensorfold/fatbin && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)"
FROM ${BASEIMG}
ARG TFREF
COPY --from=build /opt/tensorfold/native /opt/tensorfold/native
COPY --from=build /opt/tensorfold/bin /opt/tensorfold/bin
COPY --from=build /opt/tensorfold/fatbin /opt/tensorfold/fatbin
COPY --from=build /source-manifest.txt /opt/tensorfold/SOURCE-MANIFEST.txt
LABEL tf.kernels=embedded ots597b.tf-ref="${TFREF}"
DOCKERFILE
{
  echo "BUILD_START $(date -Is) TAG $TAG JOBS $JOBS BASEIMG $BASEIMG"
  echo "MEM_BEFORE $(free -g | awk '/Mem:/{print "total="$2" used="$3" avail="$7}')"
  echo "TREE_TARBALL $(sha256sum "$TARBALL")"
  set +e
  docker build -t "$TAG" --build-arg BASE_IMAGE="$BASE_IMAGE" --build-arg BASEIMG="$BASEIMG" \
    --build-arg ZIG_VERSION="$ZIG_VERSION" --build-arg ZIG_SHA256="$ZIG_SHA256" \
    --build-arg TFREF=7e4f662d539a14057d019be5881f1a29af4d298e --build-arg JOBS="$JOBS" -f "$B/Dockerfile" "$ctx"
  rc=$?
  echo "MEM_AFTER $(free -g | awk '/Mem:/{print "total="$2" used="$3" avail="$7}')"
  echo "BUILD_RC=$rc"
  docker image inspect "$TAG" --format 'IMAGE_ID {{.Id}} CREATED {{.Created}}' 2>&1
  echo "BUILD_DONE $(date -Is) rc=$rc"
  exit $rc
} > "$B/log/build.log" 2>&1
