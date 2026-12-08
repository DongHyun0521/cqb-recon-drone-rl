#!/bin/bash
# 확장 2번(귀환) PPO 평가 (Claude 작성, 2026-11-29): 시드 0·1·2 final/best_model, 확률적 100판 → 실험결과/ev_ret1_ppo_s*.txt
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
for S in 0 1 2; do
  F=models/ppo_random20_ret_r2_cnn_ego_fashmh_s$S
  { $P "$SP/ret_diag.py" $F ppo final_model 100 stoch
    $P "$SP/ret_diag.py" $F ppo best_model 100 stoch
  } > "$SP/ev_ret1_ppo_s$S.txt" 2>&1 &
done
wait
cat "$SP"/ev_ret1_ppo_s*.txt | grep -v -i warn
