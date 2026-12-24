#!/usr/bin/env bash
# limitsfs.sh TAG REF OUT - docs/kernel-contract.md's limits run for every release SM: in the build image (nvcc of
# ~/qwen-zig/scripts/config.sh's BASE_IMAGE), TensorFold at commit REF built with `zig build fatbins
# kernel-contract-fatbins install -Dsm=80,86,89,120,121`, then `tf-cuda-test kernel-contract-limits zig-out/fatbin` on
# the GPU. Writes OUT/limits-build.log and OUT/limits.out, removes the image (tensorfold-limits:TAG) afterwards.
set -uo pipefail
TAG=${1:?tag}; REF=${2:?commit}; OUT=${3:?dir}
cd "$HOME/work/target" || exit 1
source ~/qwen-zig/scripts/config.sh
mkdir -p "$OUT"
IMG=tensorfold-limits:$TAG
if docker image inspect "$IMG" > /dev/null 2>&1; then echo "image $IMG exists: refusing to reuse it" > "$OUT/limits.out"; exit 1; fi
ctx=$(mktemp -d "$PWD/ctx.XXXXXX")
trap 'rm -rf -- "$ctx"; docker image rm "$IMG" > /dev/null 2>&1' EXIT
timeout 7200 docker build --progress=plain -t "$IMG" --build-arg BASE_IMAGE="$BASE_IMAGE" \
  --build-arg TF_REPO=git://192.168.99.16/up-pr/tf --build-arg TF_REF="$REF" --build-arg ZIG_VERSION="$ZIG_VERSION" \
  --build-arg ZIG_SHA256="$ZIG_SHA256" -f - "$ctx" > "$OUT/limits-build.log" 2>&1 <<'DOCKERFILE'
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG ZIG_VERSION
ARG ZIG_SHA256
RUN curl -fsSL -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-aarch64-linux-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz
ARG TF_REPO
ARG TF_REF
RUN git init -q /tensorfold && cd /tensorfold && git remote add origin "${TF_REPO}" && \
    git fetch -q --depth 1 origin "${TF_REF}" && git checkout -q --detach FETCH_HEAD && \
    echo "SOURCE $(git rev-parse HEAD)" && echo "NVCC $(/usr/local/cuda/bin/nvcc --version | tail -2 | tr '\n' ' ')"
RUN cd /tensorfold && /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast -Dsm=80,86,89,120,121 \
      -j"$(nproc)" fatbins kernel-contract-fatbins install && ls zig-out/fatbin | wc -l
DOCKERFILE
rc=$?
echo "BUILD rc $rc" > "$OUT/limits.out"
[ "$rc" = 0 ] || exit "$rc"
docker run --rm --gpus all --ipc=host -w /tensorfold --entrypoint sh "$IMG" -c \
  'ls zig-out/fatbin | wc -l; ./zig-out/bin/tf-cuda-test kernel-contract-limits zig-out/fatbin; echo "exit $?"' >> "$OUT/limits.out" 2>&1
grep -a -E '^exit 0$' "$OUT/limits.out" > /dev/null
