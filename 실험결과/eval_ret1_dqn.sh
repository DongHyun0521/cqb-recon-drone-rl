#!/bin/bash
# 확장 2번(귀환) DQN 평가 (Claude 작성, 2026-11-29): 시드 0·1·2, final 무작위 10% / final·best 확률로 고르기(T=1), 100판
# → 실험결과/ev_ret1_dqn_s*.txt
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
for S in 0 1 2; do
  F=models/dqn_random20_ret_r2_cnn_ego_fashmhn3_s$S
  { $P "$SP/ret_diag.py" $F dqn final_model 100 eps10
    $P "$SP/ret_diag.py" $F dqn final_model 100 soft1
    $P "$SP/ret_diag.py" $F dqn best_model 100 soft1
  } > "$SP/ev_ret1_dqn_s$S.txt" 2>&1 &
done
wait
cat "$SP"/ev_ret1_dqn_s*.txt | grep -v -i warn
