#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

BIN="$ROOT/build/nh_eval_autopsy"
SRC="$ROOT/tools/nethack/nh_eval_autopsy.cu"
HDR="$ROOT/tools/nethack/nh_tape_fmt.h"
DEPS=(
    "$SRC" "$HDR"
    "$ROOT/ocean/nethack/nethack.h"
    "$ROOT/ocean/nethack/nethack.cu"
    "$ROOT/ocean/nethack/netlib.h"
    "$ROOT/src/ocean.cu"
    "$ROOT/src/pufferl.cu"
)

NEED_BUILD=0
if [ ! -x "$BIN" ]; then
    NEED_BUILD=1
else
    for dep in "${DEPS[@]}"; do
        if [ "$dep" -nt "$BIN" ]; then NEED_BUILD=1; break; fi
    done
fi

if [ "$NEED_BUILD" = "1" ]; then
    echo "Building $BIN..." >&2
    PH_DIR="vendor/pufferhack"
    make -C "$PH_DIR" -j"$(nproc)" all >&2
    PH_LIB="$ROOT/$PH_DIR/build"

    CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
    [ -x "$CUDA_HOME/bin/nvcc" ] || CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"

    RAYLIB_NAME="raylib-5.5_linux_amd64"
    RAYLIB_A="$RAYLIB_NAME/lib/libraylib.a"

    # Auto-detect float32 on Pascal/Turing (cc < 8.0), BF16 on Ampere/Ada/Blackwell unless overridden
    CC_MAJOR="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | cut -d. -f1 || echo 8)"
    PREC_FLAG=""
    if [ "${NH_FLOAT:-0}" = "1" ] || [ "${CC_MAJOR:-8}" -lt 8 ]; then
        PREC_FLAG="-DPRECISION_FLOAT"
    fi

    NCCL_IFLAG=""
    NCCL_LFLAG=""
    for dir in /usr/include /usr/local/cuda/include; do
        [ -f "$dir/nccl.h" ] && NCCL_IFLAG="-I$dir" && break
    done
    for dir in /usr/lib/x86_64-linux-gnu /usr/local/cuda/lib64; do
        if [ -f "$dir/libnccl.so" ] || [ -f "$dir/libnccl.so.2" ]; then NCCL_LFLAG="-L$dir"; break; fi
    done

    mkdir -p "$ROOT/build"
    "$CUDA_HOME/bin/nvcc" -O2 --threads 0 -arch="${NVCC_ARCH:-native}" -std=c++17 \
        -I. -Isrc -Iocean/nethack -Itools/nethack -Ivendor \
        -I"./$RAYLIB_NAME/include" -I"./$PH_DIR/include" -I"./$PH_DIR/src/third_party/fcontext/include" \
        -I"$CUDA_HOME/include" -I"$CUDA_HOME/include/cccl" $NCCL_IFLAG \
        -DENV_HEADER=\"ocean/nethack/nethack.h\" \
        -DENV_NAME=nethack \
        -DPUFFER_ENV_NAME=\"nethack\" \
        -DPUFFER_NETHACK \
        -Xcompiler=-DPLATFORM_DESKTOP \
        -Xcompiler=-fopenmp \
        -Xcompiler=-Wno-narrowing \
        -Xcompiler=-Wno-unreachable-code \
        --diag-suppress=2361 --diag-suppress=111 --diag-suppress=128 \
        $PREC_FLAG \
        "$SRC" \
        "$RAYLIB_A" \
        -L"$CUDA_HOME/lib64" $NCCL_LFLAG \
        -L"$PH_LIB" -lpufferhack -Xlinker -rpath -Xlinker "$PH_LIB" -ldl \
        -lcudart -lnccl -lnvidia-ml -lcublas -lcusolver -lcurand \
        -lm -Xlinker=-lpthread -lomp5 -lGL \
        -o "$BIN"
    echo "Built: $BIN" >&2
fi

export NETHACKDIR="$ROOT/vendor/pufferhack/build/dat"
exec "$BIN" "$@"
