#!/usr/bin/env bash
# PoseLoop-Zero, single view: from the BOP dataset to the submission files of Tracks 1, 2 and 3.
# Finished steps are kept, so a stopped run can be started again. usage: [T1=0] run_single_view.sh dataset...   (lmo tless tudl icbin itodd hb ycbv)
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; M=PoseLoop-Zero

race() {  # race PREFIX DS PROPOSALS args...   the script appends image by image and goes on where it stopped
  local x=$1 ds=$2 cls=$3; shift 3; [ -e "${x}${ds}.done" ] && return 0
  say "race_poses.py $ds $(basename "$x")"; "$PY" "$P/race_poses.py" "$ds" "$cls" "$x" "$@"; touch "${x}${ds}.done"; }

twins_and_contrast() {  # twins_and_contrast PREFIX DS: b -> ct (render test between rivals), bw (geometric twins)
  run "$1ct_$2.jsonl" contrastive_test.py "$2" "$1b_$2_raw.jsonl" "$1ct_$2.jsonl.tmp" --gap .06 --low .75 --S 224
  run "$1bw_$2.jsonl" twin_search.py "$2" "$1b_$2_raw.jsonl" "$1bw_$2.jsonl.tmp" --ct "$1ct_$2.jsonl"; }

for ds in "$@"; do
  D=$R/t23_ T=$R/t1_ Q=$R/judge_$ds SH=$R/shift_$ds.json
  # onboarding: CAD models only
  run "$C/${ds}_templates.npz" onboard_templates.py "$ds" "$C/${ds}_templates.npz"
  run "$C/twins/$ds.json" find_twins.py "$ds"
  # proposals and 2D class scores
  run "$C/${ds}_props.jsonl" propose_sam3.py "$ds" "$C/${ds}_props.jsonl.tmp" --prompts object,item,toy,part --thr 0.05
  run "$C/${ds}_cls.jsonl" classify_proposals.py "$ds" "$C/${ds}_props.jsonl" "$C/${ds}_templates.npz" "$C/${ds}_cls.jsonl.tmp"
  run "$C/${ds}_cls2d.json" classify_2d.py "$ds" "$C/${ds}_props.jsonl" "$C/${ds}_templates.npz" "$C/${ds}_cls2d.json.tmp"
  run "$C/${ds}_det2d.json" export_2d.py "$ds" "$C/${ds}_cls2d.json" "$C/$ds"
  # hypothesis racing, twins, self-registration of depth to colour
  race "$D" "$ds" "$C/${ds}_cls.jsonl" --nbig 40 --kbig 40 --k 10 --m 5 --pairs 80
  twins_and_contrast "$D" "$ds"
  run "$SH" self_registration.py "$ds" "${D}bw_$ds.jsonl" "$SH.tmp" --minn 5
  run "${D}r_$ds.jsonl" realign.py "$ds" "${D}bw_$ds.jsonl" "$SH" "${D}r_$ds.jsonl.tmp" --w 0.5
  # second judge that sees only colour, and cross-model jumps
  run "$Q.m0" rgb_judge_fit.py "$ds" "${D}r_$ds.jsonl" "$Q.m0.tmp" --smin .7 --maxr 400 --fit 2
  run "$Q.j" cross_model_jump.py "$ds" "${D}r_$ds.jsonl" "$Q.m0" "$SH" "$Q.j.tmp"
  [ -e "$Q.jr" ] || grep -v '"k"' "$Q.j" > "$Q.jr" || true
  touch "$Q.tw" "$Q.twj" "$Q.m1" "$Q.m2" "$Q.m3"
  [ ! -s "$Q.jr" ] || run "$Q.m1" rgb_judge_fit.py "$ds" "$Q.jr" "$Q.m1.tmp" --smin .7 --maxr 400 --fit 2
  [ -s "$Q.tw" ] || "$PY" "$P/twin_rows.py" "$ds" "${D}r_$ds.jsonl" "$Q.tw" --smin .8 --fit "$Q.m0"
  [ ! -s "$Q.tw" ] || run "$Q.m2" rgb_judge_score.py "$ds" "$Q.tw" "$Q.m2.tmp" --smin 0 --maxr 1000
  [ -s "$Q.twj" ] || [ ! -s "$Q.jr" ] || "$PY" "$P/twin_rows.py" "$ds" "$Q.jr" "$Q.twj" --smin .8 --fit "$Q.m1"
  [ ! -s "$Q.twj" ] || run "$Q.m3" rgb_judge_score.py "$ds" "$Q.twj" "$Q.m3.tmp" --smin 0 --maxr 1000
  # decision: Track 2 csv, then Track 3 boxes from the same poses
  "$PY" "$P/merge_judges.py" "$ds" "${D}r_$ds.jsonl" "$Q" "$S/tmp/$ds.raw.jsonl" "$S/tmp/$ds.m6.jsonl" --jw 0 --jg .02 --jl -99 --td .3 --tl -1 --sw .5
  "$PY" "$P/decide.py" "$ds" "$S/tmp/$ds.raw.jsonl" "$S/$M-det_$ds-test.csv" --ct "${D}ct_$ds.jsonl" --lam 0.2 --m6 "$S/tmp/$ds.m6.jsonl" --ws .2 --pf .25 --wd .01 --tfiles "${D}s_${ds}_raw.jsonl"
  "$PY" "$P/rank_2d_tail.py" "${D}s_${ds}_raw.jsonl" "$C/${ds}_det2d.json" "$S/tmp/tail_$ds.json" --w 0.02 --temp 0.05 --proj "$ds" --refined "$S/tmp/$ds.raw.jsonl"
  "$PY" "$P/boxes_from_poses.py" "$S/$M-det_$ds-test.csv" "$ds" "$S/$M-t3_$ds-test.json" --tail "$S/tmp/tail_$ds.json" --low 0.1
  "$PY" "$P/check_submission.py" "$S/$M-det_$ds-test.csv" "$ds" det
  say "TRACKS_2_3_DONE $ds"
  [ "${T1:-1}" = 1 ] || continue
  # Track 1: race among the listed objects, residual search, assignment
  race "$T" "$ds" "$C/${ds}_cls.jsonl" --nbig 40 --kbig 40 --k 40 --m 5 --pairs 80 --t1 --base "$D"
  twins_and_contrast "$T" "$ds"; X=$R/t1res_
  run "$C/${ds}_residual.jsonl" residual_search.py "$ds" "${T}bw_$ds.jsonl" "${T}ct_$ds.jsonl" "$C/${ds}_residual.jsonl"
  race "$X" "$ds" "$C/${ds}_residual.jsonl" --t1 --props 300 --nbig 0 --k 40 --m 5 --pairs 30
  "$PY" "$P/merge_residual.py" "${T}bw_$ds.jsonl" "${X}b_${ds}_raw.jsonl" "${T}br_$ds.jsonl" --time "$C/${ds}_residual.jsonl.time"
  run "${T}r_$ds.jsonl" realign.py "$ds" "${T}br_$ds.jsonl" "$SH" "${T}r_$ds.jsonl.tmp" --w 0.5
  "$PY" "$P/assign_listed.py" "$ds" "${T}r_$ds.jsonl" "$S/$M-loc_$ds-test.csv" --obj logit --s0 0.8 --st 0.1 --a 0.2 --vol 0.1 --mu 0.5 --tau 0.03 --ct "${T}ct_$ds.jsonl" \
    --tfiles "${X}s_${ds}_raw.jsonl,${T}s_${ds}_raw.jsonl,${D}s_${ds}_raw.jsonl,${D}b_${ds}_raw.jsonl"
  "$PY" "$P/check_submission.py" "$S/$M-loc_$ds-test.csv" "$ds" loc
  say "TRACK_1_DONE $ds"
done
