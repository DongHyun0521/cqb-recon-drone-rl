#!/bin/bash
# 격추 벌점 강화(-50) PPO(fashmhr5hs50) 평가 (Claude 작성, 2026-12-02): eval_ret6_ppo.sh와 같은 방식, final·best, stochm, 100판
# → 실험결과/ev_ret7_ppo_s*.txt
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
for S in 0 1 2; do
  F=models/ppo_random20_ret_r2_cnn_ego_fashmhr5hs50_s$S
  { $P "$SP/ret_diag.py" $F ppo final_model 100 stochm
    $P "$SP/ret_diag.py" $F ppo best_model 100 stochm
  } > "$SP/ev_ret7_ppo_s$S.txt" 2>&1 &
done
wait
cat "$SP"/ev_ret7_ppo_s*.txt | grep -v -i warn
