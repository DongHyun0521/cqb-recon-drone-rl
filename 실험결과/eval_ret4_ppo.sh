#!/bin/bash
# 위험 비용 경로 재학습 PPO(fashmhr5) 평가 (Claude 작성, 2026-12-01): final·best, stochm(탐색 중 출발점 행동 가림), 100판
# 환경 설정은 모델 폴더의 env_kwargs.json(frontier_risk_cost=5 포함) 그대로 → 실험결과/ev_ret4_ppo_s*.txt
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
for S in 0 1 2; do
  F=models/ppo_random20_ret_r2_cnn_ego_fashmhr5_s$S
  { $P "$SP/ret_diag.py" $F ppo final_model 100 stochm
    $P "$SP/ret_diag.py" $F ppo best_model 100 stochm
  } > "$SP/ev_ret4_ppo_s$S.txt" 2>&1 &
done
wait
cat "$SP"/ev_ret4_ppo_s*.txt | grep -v -i warn
