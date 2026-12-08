#!/bin/bash
# PPO 600만 체크포인트 평가 (Claude 작성, 2026-12-03): fashmhr5k9의 ckpt_6000320(=600만) 100판 stochm
#  → DQN 600만(fashmhn3kbr5k6, soft 73.3%)과 같은 학습량 비교용. 결과 실험결과/ev_ret8_ppo600_s*.txt
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
for S in 0 1 2; do
  F=models/ppo_random20_ret_r2_cnn_ego_fashmhr5k9_s$S
  CK=$(ls "$F/checkpoints" | grep '^ckpt_6000' | head -1); CK=checkpoints/${CK%.zip}
  $P "$SP/ret_diag.py" $F ppo $CK 100 stochm > "$SP/ev_ret8_ppo600_s$S.txt" 2>&1 &
done
wait
cat "$SP"/ev_ret8_ppo600_s*.txt | grep -v -i warn
