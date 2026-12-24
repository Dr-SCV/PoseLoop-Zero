#!/usr/bin/env bash
# official BOP scores for the datasets whose test ground truth is public (LM-O, T-LESS, TUD-L, IC-BIN, YCB-V)
# usage: [EVAL_PYTHON=python] [TARGETS=test_targets_bop19.json] evaluate.sh det|loc|2d result_file     det: 6D detection AP, loc: 6D localization AR, 2d: 2D detection AP
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; k=$1; f=$2; TK=${BOP_TOOLKIT_DIR:-$ROOT/third_party/bop_toolkit}; E=$POSELOOP_WORK/eval; V=${EVAL_PYTHON:-$PY}; mkdir -p "$E"
export PYTHONPATH=$TK:${PYTHONPATH:-} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYOPENGL_PLATFORM=egl
case $k in det) s="eval_bop24_pose.py --num_workers 6";; loc) s="eval_bop19_pose.py --num_workers 6";; 2d) s="eval_bop22_coco.py --ann_type bbox";; *) echo "det, loc or 2d"; exit 1;; esac
cd "$TK/scripts"; "$V" $s --results_path "$(dirname "$f")" --eval_path "$E" --targets_filename "${TARGETS:-test_targets_bop19.json}" --result_filenames "$(basename "$f")" > "$E/$(basename "$f").log" 2>&1 || { tail -5 "$E/$(basename "$f").log"; exit 1; }
n=$(basename "$f"); cat "$E/${n%.*}"/scores_bop*.json
