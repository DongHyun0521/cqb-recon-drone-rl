#!/bin/bash
# '숨기' 행동 재학습 DQN(fashmhn3kbr5h) 평가 (Claude 작성, 2026-12-02): eval_ret4_dqn.sh와 같은 방식, final·best, soft1m / eps10m, 100판
# → 실험결과/ev_ret6_dqn_s*.txt
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
for S in 0 1 2; do
  F=models/dqn_random20_ret_r2_cnn_ego_fashmhn3kbr5h_s$S
  { $P "$SP/ret_diag.py" $F dqn final_model 100 soft1m
    $P "$SP/ret_diag.py" $F dqn final_model 100 eps10m
    $P "$SP/ret_diag.py" $F dqn best_model 100 soft1m
  } > "$SP/ev_ret6_dqn_s$S.txt" 2>&1 &
done
wait
cat "$SP"/ev_ret6_dqn_s*.txt | grep -v -i warn
