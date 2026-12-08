#!/bin/bash
# DQN 600만 이어 학습(fashmhn3kbr5k6) 평가 (Claude 작성, 2026-12-01): eval_ret4_dqn.sh와 같은 방식, final·best, soft1m / eps10m, 100판
# 환경 설정은 모델 폴더의 env_kwargs.json(frontier_risk_cost=5 포함) 그대로 → 실험결과/ev_ret5_dqn_s*.txt
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
for S in 0 1 2; do
  F=models/dqn_random20_ret_r2_cnn_ego_fashmhn3kbr5k6_s$S
  { $P "$SP/ret_diag.py" $F dqn final_model 100 soft1m
    $P "$SP/ret_diag.py" $F dqn final_model 100 eps10m
    $P "$SP/ret_diag.py" $F dqn best_model 100 soft1m
  } > "$SP/ev_ret5_dqn_s$S.txt" 2>&1 &
done
wait
cat "$SP"/ev_ret5_dqn_s*.txt | grep -v -i warn
