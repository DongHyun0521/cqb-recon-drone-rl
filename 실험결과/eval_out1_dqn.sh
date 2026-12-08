#!/bin/bash
# 확장 1번 DQN 최종 평가 (Claude 작성, 2026-11-28): 시드 0·1·2 final/best_model, 무작위 행동 10%와 0% 각 100판 (실내 2번 55.0%와 같은 방식)
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
for S in ${SEEDS:-0 1 2}; do
  F=models/dqn_random20_ret_r2_cnn_ego_fashmn3_s$S
  { for M in final_model best_model; do
      $P "$SP/out1_ckpt_diag.py" $F dqn $M 100 eps10
      $P "$SP/out1_ckpt_diag.py" $F dqn $M 100 det
    done
  } > "$SP/ev_out1_dqn_s$S.txt" 2>&1 &
done
wait
cat "$SP"/ev_out1_dqn_s*.txt
