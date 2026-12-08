#!/bin/bash
# 귀환 DQN 원인 진단 실행 (Claude 작성, 2026-11-29) → 실험결과/ret_dqn_diag_*.txt
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
for S in 0 1 2; do
  $P "$SP/ret_dqn_diag.py" models/dqn_random20_ret_r2_cnn_ego_fashmhn3_s$S dqn 30 soft1 > "$SP/ret_dqn_diag_ret_s$S.txt" 2>&1 &
done
$P "$SP/ret_dqn_diag.py" models/dqn_random20_ret_r2_cnn_ego_fashmn3_s0 dqn 30 soft1 > "$SP/ret_dqn_diag_out1_s0.txt" 2>&1 &
$P "$SP/ret_dqn_diag.py" models/ppo_random20_ret_r2_cnn_ego_fashmh_s0 ppo 30 stoch > "$SP/ret_dqn_diag_ppo_s0.txt" 2>&1 &
wait
cat "$SP"/ret_dqn_diag_*.txt | grep -v -i warn
