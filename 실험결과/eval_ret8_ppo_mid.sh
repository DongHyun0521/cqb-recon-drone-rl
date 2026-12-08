#!/bin/bash
# PPO 이어 학습(fashmhr5k9) 중간 지점 평가 (Claude 작성, 2026-12-03): 600만에서 67%로 떨어져 언제부터인지 확인
#  320만(이어 학습 직후)·460만 체크포인트, 100판 stochm → 실험결과/ev_ret8_ppo_mid_s*.txt
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
for S in 0 1 2; do
  F=models/ppo_random20_ret_r2_cnn_ego_fashmhr5k9_s$S
  { $P "$SP/ret_diag.py" $F ppo checkpoints/ckpt_3200320_steps 100 stochm
    $P "$SP/ret_diag.py" $F ppo checkpoints/ckpt_4600320_steps 100 stochm
  } > "$SP/ev_ret8_ppo_mid_s$S.txt" 2>&1 &
done
wait
cat "$SP"/ev_ret8_ppo_mid_s*.txt | grep -v -i warn
