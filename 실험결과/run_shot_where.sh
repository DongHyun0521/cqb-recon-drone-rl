#!/bin/bash
# 확장 1번 격추 위치 진단 일괄 실행 (Claude 작성, 2026-11-28) → 실험결과/shot_where_out1_<태그>_s*.txt
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
for T in fashm fashmcw; do for S in 0 1 2; do
  $P "$SP/shot_where_out1.py" models/ppo_random20_ret_r2_cnn_ego_${T}_s$S ppo 100 > "$SP/shot_where_out1_${T}_s$S.txt" 2>&1 &
done; done
wait
cat "$SP"/shot_where_out1_*_s*.txt
