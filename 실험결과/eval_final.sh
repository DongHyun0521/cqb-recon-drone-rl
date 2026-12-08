#!/bin/bash
# 최종 통합 평가 (Claude 작성, 2026-12-02): 전체 조건(창문 + 실외 출발 + 귀환, 20x20, 적 4종류, 안전 탐색 95%)에서
# 무작위 드론 / 규칙 드론 / PPO / DQN을 같은 100판(시드 10000~10099)으로 평가 → 실험결과/ev_final_*.txt
# PPO = fashmhr5 마지막 모델(확률로 고르기), DQN = fashmhn3kbr5 마지막 모델(점수 비례), 둘 다 위험 비용 5 재학습 300만
# 무작위·규칙 드론은 PPO s0 폴더의 환경 설정(env_kwargs.json)을 그대로 씀
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
PF=models/ppo_random20_ret_r2_cnn_ego_fashmhr5
DF=models/dqn_random20_ret_r2_cnn_ego_fashmhn3kbr5
{ for R in 0 1 2; do RSEED=$R $P "$SP/ret_diag.py" ${PF}_s0 random - 100 none; done
  $P "$SP/ret_diag.py" ${PF}_s0 rule - 100 none
} > "$SP/ev_final_base.txt" 2>&1 &
for S in 0 1 2; do
  $P "$SP/ret_diag.py" ${PF}_s$S ppo final_model 100 stochm > "$SP/ev_final_ppo_s$S.txt" 2>&1 &
  $P "$SP/ret_diag.py" ${DF}_s$S dqn final_model 100 soft1m > "$SP/ev_final_dqn_s$S.txt" 2>&1 &
done
wait
cat "$SP"/ev_final_base.txt "$SP"/ev_final_ppo_s*.txt "$SP"/ev_final_dqn_s*.txt | grep -v -i warn
