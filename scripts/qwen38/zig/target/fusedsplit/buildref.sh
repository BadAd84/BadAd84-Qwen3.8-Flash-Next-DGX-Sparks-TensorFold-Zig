#!/usr/bin/env bash
# buildref.sh TAG REF - tensorfold-qwen38:TAG = the recipe's Zig image with tensorfold-native, tf-cuda-test and the
# fatbins rebuilt from TensorFold at commit REF (the box's mirror, git://192.168.99.16/up-pr/tf), no patches: every arm
# of a receipt is built here the same way from its own commit. Refuses an existing tag. The log (build-TAG.log) has the
# source commit, nvcc and Zig of the build stage. Then relabels the image so the recipe boots it.
set -euo pipefail
TAG=${1:?tag}; REF=${2:?commit}
cd "$HOME/work/target"
source ~/qwen-zig/scripts/config.sh
BASEIMG=${BASEIMG:-tensorfold-qwen38:zig-db28187}
if docker image inspect "tensorfold-qwen38:$TAG" > /dev/null 2>&1; then echo "image $TAG exists: refusing to reuse it"; exit 1; fi
ctx=$(mktemp -d "$PWD/ctx.XXXXXX")
trap 'rm -rf -- "$ctx"' EXIT
exec > "build-$TAG.log" 2>&1
echo "buildref $TAG $REF base $BASE_IMAGE runtime $BASEIMG zig $ZIG_VERSION"
docker build --progress=plain -t "tensorfold-qwen38:$TAG" --build-arg BASE_IMAGE="$BASE_IMAGE" --build-arg BASEIMG="$BASEIMG" \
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
    git fetch -q --depth 1 origin "${TF_REF}" && git checkout -q --detach FETCH_HEAD && \
    echo "SOURCE $(git rev-parse HEAD)" && echo "NVCC $(/usr/local/cuda/bin/nvcc --version | tail -2 | tr '\n' ' ')" && \
    echo "ZIG $(/opt/zig/zig version)"
RUN cd /tensorfold && /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast --prefix /opt/tensorfold \
      -j"$(nproc)" fatbins install native && test -x /opt/tensorfold/native/bin/tensorfold-native
FROM ${BASEIMG}
COPY --from=build /opt/tensorfold/native /opt/tensorfold/native
COPY --from=build /opt/tensorfold/bin /opt/tensorfold/bin
COPY --from=build /opt/tensorfold/fatbin /opt/tensorfold/fatbin
DOCKERFILE
echo "BUILT tensorfold-qwen38:$TAG"
bash ~/work/lanes/fp4port/relabel.sh "tensorfold-qwen38:$TAG" embedded
