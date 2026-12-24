#!/usr/bin/env bash
# locations and settings shared by all scripts; every variable can be set before the call
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export BOP_PATH=${BOP_PATH:-$ROOT/bop_data} POSELOOP_WORK=${POSELOOP_WORK:-$ROOT/outputs}
export WAPR_DIR=${WAPR_DIR:-$ROOT/third_party/WAPR} METRIC6D_DIR=${METRIC6D_DIR:-$ROOT/third_party/Metric6D}
export WAPR_RENDERER=${WAPR_RENDERER:-nvdiffrast} WAPR_BACKEND=${WAPR_BACKEND:-torch}   # trt = TensorRT, as in our timing
PY=${PYTHON:-python} P=$ROOT/poseloop_zero C=$POSELOOP_WORK/cache R=$POSELOOP_WORK/raw S=$POSELOOP_WORK/submissions
mkdir -p "$C" "$R" "$S/tmp"
say() { echo "$(date '+%F %T') $*"; }
# run FILE script args...: skipped when FILE exists; the script writes FILE.tmp, which gets its name only after success
run() { local f=$1 s=$2; shift 2; [ -s "$f" ] && return 0; say "$s -> $(basename "$f")"; "$PY" "$P/$s" "$@" || { say "$s FAILED"; return 1; }; [ -e "$f.tmp" ] && mv "$f.tmp" "$f"; [ -s "$f" ]; }
