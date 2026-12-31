#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [ $# -lt 2 ]; then
    echo "Usage: $0 <hero.nhtape> <out.mp4> [--max-seconds S] [--qa-dir DIR]" >&2
    exit 1
fi
TAPE="$1"
OUT_MP4="$2"
shift 2

REC_BIN="$ROOT/build/nh_record"
REN_BIN="$ROOT/build/nh_render"
PH_DIR="vendor/pufferhack"
PH_LIB="$ROOT/$PH_DIR/build"

mkdir -p "$ROOT/build" "$(dirname "$OUT_MP4")"

if [ ! -x "$REC_BIN" ] || [ tools/nethack/nh_record.c -nt "$REC_BIN" ] || [ tools/nethack/nh_tape_fmt.h -nt "$REC_BIN" ] || [ ocean/nethack/nethack.h -nt "$REC_BIN" ]; then
    echo "Building $REC_BIN..." >&2
    make -C "$PH_DIR" -j"$(nproc)" all >&2
    clang -O2 -I. -Isrc -Iocean/nethack -Itools/nethack -Ivendor \
        -I"./$PH_DIR/include" -I"./$PH_DIR/src/third_party/fcontext/include" \
        -I"./raylib-5.5_linux_amd64/include" \
        -DPUFFER_NETHACK -Wno-unused-function \
        tools/nethack/nh_record.c \
        -L"$PH_LIB" -lpufferhack -Wl,-rpath,"$PH_LIB" -ldl -lm -lpthread \
        -o "$REC_BIN"
fi

if [ ! -x "$REN_BIN" ] || [ tools/nethack/nh_render.c -nt "$REN_BIN" ] || [ tools/nethack/nh_font_atlas.h -nt "$REN_BIN" ] || [ tools/nethack/nh_tape_fmt.h -nt "$REN_BIN" ]; then
    echo "Building $REN_BIN..." >&2
    clang -O2 -Itools/nethack tools/nethack/nh_render.c -lm -o "$REN_BIN"
fi

NHREC="${OUT_MP4%.mp4}.nhrec"
export NETHACKDIR="$ROOT/vendor/pufferhack/build/dat"
"$REC_BIN" "$TAPE" "$NHREC"
"$REN_BIN" "$NHREC" "$OUT_MP4" "$@"
