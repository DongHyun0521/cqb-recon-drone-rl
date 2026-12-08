#!/bin/bash
# PPO 마지막 단계(적 2~4명) 모델을 시드 0과 같은 방식으로 평가. 사용: bash eval_ppo_seed.sh <시드>
S=$1
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # 이 스크립트가 있는 폴더 (cqb_drone/실험결과)
cd "$SP/.." || exit 1  # cqb_drone 폴더
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
F=models/ppo_random20_r2_cnn_ego_r2_s$S; OUT="$SP/e24_ppo_s$S.txt"
{ $P "$SP/eval_run.py" $F ppo 100
  $P "$SP/diag.py" $F ppo stoch same 100
  $P "$SP/ckpt_trend.py" $F ppo 100 checkpoints/ckpt_1000000_steps checkpoints/ckpt_2000000_steps best_model final_model
} > "$OUT" 2>&1
echo "평가 끝: $OUT"
