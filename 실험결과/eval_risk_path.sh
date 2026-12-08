#!/bin/bash
# 위험 비용 경로(frontier_risk_cost) 평가만 시험 (Claude 작성, 2026-12-01): 재학습 없이 기존 모델에 옵션만 켜서 100판
# PPO 300만(fashmh, stochm) 비용 2/5/10, 규칙 드론 비용 0/2/5/10, 귀환 개선 DQN(fashmhn3kb, soft1m) 비용 5
# → 실험결과/ev_risk_*.txt
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
for S in 0 1 2; do
  F=models/ppo_random20_ret_r2_cnn_ego_fashmh_s$S
  { for K in 2 5 10; do EXTRA=frontier_risk_cost=$K $P "$SP/ret_diag.py" $F ppo final_model 100 stochm; done
  } > "$SP/ev_risk_ppo_s$S.txt" 2>&1 &
done
{ for K in 0 2 5 10; do EXTRA=frontier_risk_cost=$K $P "$SP/ret_diag.py" models/ppo_random20_ret_r2_cnn_ego_fashmh_s0 rule - 100 rule; done
} > "$SP/ev_risk_rule.txt" 2>&1 &
{ for S in 0 1 2; do EXTRA=frontier_risk_cost=5 $P "$SP/ret_diag.py" models/dqn_random20_ret_r2_cnn_ego_fashmhn3kb_s$S dqn final_model 100 soft1m; done
} > "$SP/ev_risk_dqn.txt" 2>&1 &
wait
cat "$SP"/ev_risk_*.txt | grep -v -i warn
