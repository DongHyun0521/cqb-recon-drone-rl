#!/bin/bash
# '위험하면 잠깐 기다리기'(risk_wait) 평가만 시험 (Claude 작성, 2026-12-01): 재학습 없이 위험 비용 5 재학습 모델에 옵션만 켜서 100판
# PPO(fashmhr5, stochm) 기다리기 3/5/10, 규칙 드론(비용 5) 기다리기 3/5/10, DQN(fashmhn3kbr5, soft1m) 기다리기 5
# 비교 기준(기다리기 없음): PPO 82/81/81, 규칙 73%, DQN 75/70/70 → 실험결과/ev_wait_*.txt
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
for S in 0 1 2; do
  F=models/ppo_random20_ret_r2_cnn_ego_fashmhr5_s$S
  { for W in 3 5 10; do EXTRA=risk_wait=$W $P "$SP/ret_diag.py" $F ppo final_model 100 stochm; done
  } > "$SP/ev_wait_ppo_s$S.txt" 2>&1 &
done
{ for W in 3 5 10; do EXTRA=risk_wait=$W $P "$SP/ret_diag.py" models/ppo_random20_ret_r2_cnn_ego_fashmhr5_s0 rule - 100 rule; done
} > "$SP/ev_wait_rule.txt" 2>&1 &
{ for S in 0 1 2; do EXTRA=risk_wait=5 $P "$SP/ret_diag.py" models/dqn_random20_ret_r2_cnn_ego_fashmhn3kbr5_s$S dqn final_model 100 soft1m; done
} > "$SP/ev_wait_dqn.txt" 2>&1 &
wait
cat "$SP"/ev_wait_*.txt | grep -v -i warn
