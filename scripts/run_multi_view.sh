#!/usr/bin/env bash
# PoseLoop-Zero-MV: joint use of all test images of a scene, on top of the files of run_single_view.sh. CPU only. usage: run_multi_view.sh dataset...
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; M=PoseLoop-Zero-MV; I=PoseLoop-Zero
for ds in "$@"; do
  f=$S/$M-det_$ds-test.csv; s=$S/$I-det_$ds-test.csv
  OMP_NUM_THREADS=1 "$PY" "$P/multiview_fuse.py" "$ds" "$s" "$S/tmp/$ds.raw.jsonl" "$S/tmp/$ds.m6.jsonl" "$S/tmp/$ds"
  OMP_NUM_THREADS=4 "$PY" "$P/multiview_output.py" "$ds" "$s" "$S/tmp/$ds.pkl" "$f"
  "$PY" "$P/check_submission.py" "$f" "$ds" det
  "$PY" "$P/boxes_from_poses.py" "$f" "$ds" "$S/$M-t3_$ds-test.json" --tail "$S/tmp/tail_$ds.json" --low 0.1
  if [ -s "$S/$I-loc_$ds-test.csv" ]; then
    "$PY" "$P/multiview_listed.py" "$ds" "$f" "$S/$M-loc_$ds-test.csv" "$S/$I-loc_$ds-test.csv" "$S/tmp/$ds.pkl"
    "$PY" "$P/check_submission.py" "$S/$M-loc_$ds-test.csv" "$ds" loc
  fi
  say "MULTI_VIEW_DONE $ds"
done
