#!/usr/bin/env bash
# rf2build.sh TAG REF (spark6, ~/work/target): tensorfold-qwen38:TAG from the TensorFold commit REF on up-pr/tf, no
# patches: build_patches.sh's two stages (tensorfold-native, its bin with tf-cuda-test, the fatbins), then the label the
# recipe's start.sh gates on, as build_rung.sh sets it. Main and a branch built this way differ only in their trees.
set -euo pipefail
TAG=$1; REF=$2
cd "$HOME/work/target"
source ~/qwen-zig/scripts/config.sh
BASEIMG=${BASEIMG:-tensorfold-qwen38:zig-db28187}
ctx=$(mktemp -d "$PWD/rf2ctx.XXXXXX"); trap 'rm -rf -- "$ctx"' EXIT
docker build -t "tensorfold-qwen38:$TAG" --build-arg BASE_IMAGE="$BASE_IMAGE" --build-arg BASEIMG="$BASEIMG" \
  --build-arg TF_REPO=git://192.168.99.16/up-pr/tf --build-arg TF_REF="$REF" --build-arg ZIG_VERSION="$ZIG_VERSION" \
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
RUN cd /tensorfold && /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast --prefix /opt/tensorfold \
      -j"$(nproc)" fatbins install native && test -x /opt/tensorfold/native/bin/tensorfold-native
FROM ${BASEIMG}
COPY --from=build /opt/tensorfold/native /opt/tensorfold/native
COPY --from=build /opt/tensorfold/bin /opt/tensorfold/bin
COPY --from=build /opt/tensorfold/fatbin /opt/tensorfold/fatbin
DOCKERFILE
bash ~/work/lanes/fp4port/relabel.sh "tensorfold-qwen38:$TAG" embedded > /dev/null
echo "BUILT tensorfold-qwen38:$TAG"
