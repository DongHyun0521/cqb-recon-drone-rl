#!/bin/bash
# 사용: bash eval_tag.sh <태그> [평가 때 추가 설정 EXTRA2]
T=$1; X2=$2
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # 이 스크립트가 있는 폴더 (cqb_drone/실험결과)
cd "$SP/.." || exit 1  # cqb_drone 폴더
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
SD=${SEED:-0}; F=models/ppo_random20_r2_cnn_ego_${T}_s$SD; OUT="$SP/ev_${T}_s$SD.txt"
{ $P "$SP/diag.py" $F ppo stoch random20_r2 100
  $P "$SP/shot_diag.py" $F ppo stoch 100
  $P "$SP/det_eval.py" $F 100
  for M in final_model best_model checkpoints/ckpt_1000000_steps checkpoints/ckpt_2000000_steps; do
    echo "[$M]"; MODEL=$M $P "$SP/thresh_eval.py" $F ppo stoch 100; done
  if [ -n "$X2" ]; then echo "[평가 때 추가: $X2]"; EXTRA=$X2 $P "$SP/thresh_eval.py" $F ppo stoch 100; fi
} > "$OUT" 2>&1
echo "평가 끝: $OUT"
