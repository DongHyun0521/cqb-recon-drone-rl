#!/bin/bash
# 귀환 개선 PPO(600만, fashmhk6) 평가 (Claude 작성, 2026-11-30): final·best, 확률 선택 + 탐색 중 출발점 가림(stochm), 100판
# → 실험결과/ev_ret2_ppo_s*.txt
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
for S in 0 1 2; do
  F=models/ppo_random20_ret_r2_cnn_ego_fashmhk6_s$S
  { $P "$SP/ret_diag.py" $F ppo final_model 100 stochm
    $P "$SP/ret_diag.py" $F ppo best_model 100 stochm
  } > "$SP/ev_ret2_ppo_s$S.txt" 2>&1 &
done
wait
cat "$SP"/ev_ret2_ppo_s*.txt | grep -v -i warn
