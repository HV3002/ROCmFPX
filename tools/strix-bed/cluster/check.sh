#!/bin/sh
# Strix tune bed, cluster side: correctness of the Vulkan kernels (lavapipe) and a gfx1151 HIP build check.
#   tools/strix-bed/cluster/check.sh <fork checkout> [vulkan|hip|all] [ops]
# Runs as the calling user (no root-owned files), builds into <checkout>/build-bed-*, never downloads models.
set -eu
SRC=$(cd "$1" && pwd)
WHAT=${2:-all}
OPS=${3:-MUL_MAT,MUL_MAT_ID,MOE_UP_GATE_GLU,GET_ROWS}
JOBS=${JOBS:-16}
HERE=$(cd "$(dirname "$0")" && pwd)
U="$(id -u):$(id -g)"

if [ "$WHAT" = vulkan ] || [ "$WHAT" = all ]; then
    docker build -q -t strix-bed-vulkan -f "$HERE/Dockerfile.vulkan" "$HERE"
    docker run --rm --user "$U" -e HOME=/tmp -v "$SRC":/src -w /src strix-bed-vulkan sh -c "
        cmake -B build-bed-vk -G Ninja -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF >/dev/null &&
        cmake --build build-bed-vk --target test-backend-ops -j $JOBS >/dev/null &&
        for o in \$(echo $OPS | tr , ' '); do ./build-bed-vk/bin/test-backend-ops -o \$o -b Vulkan0 | tail -3; done"
fi

if [ "$WHAT" = hip ] || [ "$WHAT" = all ]; then
    docker build -q -t strix-bed-hip -f "$HERE/Dockerfile.hip" "$HERE"
    docker run --rm --user "$U" -e HOME=/tmp -v "$SRC":/src -w /src strix-bed-hip sh -c "
        cmake -B build-bed-hip -G Ninja -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF >/dev/null &&
        cmake --build build-bed-hip --target ggml-hip -j $JOBS | tail -2"
    # our weight types without a HIP mat-vec kernel run on the CPU under ROCm
    for t in ROCMIQ2_XXS ROCMIQ1_S Q2_0_ROCMFPL Q1_0_ROCMFPT Q4_0_ROCMFP4 Q4_0_ROCMFP4_FAST Q6_0_ROCMFPX Q8_0_ROCMFPX; do
        n=$(grep -c "GGML_TYPE_$t\b" "$SRC/ggml/src/ggml-cuda/mmvq.cu" || true)
        echo "HIP mmvq $t: $([ "$n" -gt 0 ] && echo yes || echo MISSING)"
    done
fi
