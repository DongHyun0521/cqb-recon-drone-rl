#!/bin/bash
# 2걸음 앞 위험 예측(risk_cost2) 평가만 (Claude 작성, 2026-12-02): 재학습 없이 EXTRA로 평가 때만 켬, 같은 100판
# 규칙 드론: 0(기존과 같은지 확인, 73%여야 함) / 1 / 2 / 5, PPO fashmhr5 마지막 모델: 2 / 5 → 실험결과/ev_risk2_*.txt
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
PF=models/ppo_random20_ret_r2_cnn_ego_fashmhr5
for C in 0 1 2 5; do
  EXTRA=risk_cost2=$C $P "$SP/ret_diag.py" ${PF}_s0 rule - 100 none > "$SP/ev_risk2_rule_c$C.txt" 2>&1 &
done
for C in 2 5; do
  for S in 0 1 2; do
    EXTRA=risk_cost2=$C $P "$SP/ret_diag.py" ${PF}_s$S ppo final_model 100 stochm > "$SP/ev_risk2_ppo_c${C}_s$S.txt" 2>&1 &
  done
done
wait
cat "$SP"/ev_risk2_rule_c*.txt "$SP"/ev_risk2_ppo_c*.txt | grep -v -i warn
