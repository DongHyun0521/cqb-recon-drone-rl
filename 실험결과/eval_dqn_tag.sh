#!/bin/bash
# 사용: SEED=<시드> bash eval_dqn_tag.sh <태그>
T=$1; SD=${SEED:-0}
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # 이 스크립트가 있는 폴더 (cqb_drone/실험결과)
cd "$SP/.." || exit 1  # cqb_drone 폴더
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
F=models/dqn_random20_r2_cnn_ego_${T}_s$SD; OUT="$SP/ev_${T}_dqn_s$SD.txt"
{ for m in eps0.0 eps0.05 eps0.1; do $P "$SP/thresh_eval.py" $F dqn $m 100; done
  $P "$SP/shot_diag.py" $F dqn eps0.1 100
  $P "$SP/diag.py" $F dqn eps0.1 random20_r2 100
} > "$OUT" 2>&1
echo "평가 끝: $OUT"
