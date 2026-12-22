#!/usr/bin/env bash
# build.sh TAG [PATCH...]   (spark6, ~/work/zbuild): tensorfold-qwen38:TAG = the recipe's Zig image with
# tensorfold-native and the fatbins rebuilt from TensorFold @ TF_REF + the recipe's patches + the given OTS patches
# (applied in order with git apply). The Triton AOT kernel set is the recipe image's (untouched).
# Log build-TAG.log.
set -euo pipefail
# Native arm64 only: never build under qemu emulation (owner ban, 2026-12-22).
if [ "$(uname -m)" != aarch64 ]; then
  echo "build_zig_ots.sh: refusing to build on $(uname -m). Build natively on a free Spark inside its GPU window." >&2
  exit 64
fi
TAG=$1; shift
cd "$(dirname "$(readlink -f "$0")")"
source ~/qwen-zig/scripts/config.sh
BASEIMG=${BASEIMG:-tensorfold-qwen38:zig-db28187}
ctx=$(mktemp -d "$PWD/ctx.XXXXXX"); trap 'rm -rf -- "$ctx"' EXIT
mkdir -p "$ctx/recipe" "$ctx/ots"
cp ~/qwen-zig/patches/*.patch "$ctx/recipe/"
for p in "$@"; do cp "$p" "$ctx/ots/"; done
exec > >(tee "build-$TAG.log") 2>&1
docker build -t "tensorfold-qwen38:$TAG" --build-arg BASE_IMAGE="$BASE_IMAGE" --build-arg BASEIMG="$BASEIMG" \
  --build-arg TF_REPO="$TF_REPO" --build-arg TF_REF="$TF_REF" --build-arg ZIG_VERSION="$ZIG_VERSION" \
  --build-arg ZIG_SHA256="$ZIG_SHA256" -f - "$ctx" <<'DOCKERFILE'
ARG BASE_IMAGE
ARG BASEIMG
FROM ${BASE_IMAGE} AS build
ARG ZIG_VERSION
ARG ZIG_SHA256
RUN curl -fsSL -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz
ARG TF_REPO
ARG TF_REF
RUN git init -q /tensorfold && cd /tensorfold && git remote add origin "${TF_REPO}" && \
    git fetch -q --depth 1 origin "${TF_REF}" && git checkout -q --detach FETCH_HEAD
COPY recipe /opt/tf-patches
RUN cd /tensorfold && for p in /opt/tf-patches/*.patch; do git apply "$p" || exit 1; done
COPY ots /opt/ots-patches
RUN cd /tensorfold && for p in /opt/ots-patches/*.patch; do [ -e "$p" ] || continue; echo "applying $p"; \
      n=$(git apply --check --verbose "$p" 2>&1 | grep -c '^Checking patch'); [ "$n" -gt 0 ] || exit 1; \
      git apply "$p" || exit 1; done
RUN cd /tensorfold && /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast --prefix /opt/tensorfold \
      -j"$(nproc)" fatbins install native && test -x /opt/tensorfold/native/bin/tensorfold-native
FROM ${BASEIMG}
COPY --from=build /opt/tensorfold/native /opt/tensorfold/native
COPY --from=build /opt/tensorfold/bin /opt/tensorfold/bin
COPY --from=build /opt/tensorfold/fatbin /opt/tensorfold/fatbin
DOCKERFILE
echo "BUILT tensorfold-qwen38:$TAG"
