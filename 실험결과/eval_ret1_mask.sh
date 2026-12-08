#!/bin/bash
# 개선 1번 평가만 시험 (Claude 작성, 2026-11-29): 탐색 중 '출발점으로 한 걸음' 막기(모드 끝 m), 학습 없음, 100판
# DQN: final 확률로 고르기(soft1m)·무작위 10%(eps10m) / PPO: final 확률 선택(stochm) → 실험결과/ev_ret1_mask_*.txt
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
for S in 0 1 2; do
  F=models/dqn_random20_ret_r2_cnn_ego_fashmhn3_s$S
  { $P "$SP/ret_diag.py" $F dqn final_model 100 soft1m
    $P "$SP/ret_diag.py" $F dqn final_model 100 eps10m
  } > "$SP/ev_ret1_mask_dqn_s$S.txt" 2>&1 &
  $P "$SP/ret_diag.py" models/ppo_random20_ret_r2_cnn_ego_fashmh_s$S ppo final_model 100 stochm > "$SP/ev_ret1_mask_ppo_s$S.txt" 2>&1 &
done
wait
cat "$SP"/ev_ret1_mask_*.txt | grep -v -i warn
