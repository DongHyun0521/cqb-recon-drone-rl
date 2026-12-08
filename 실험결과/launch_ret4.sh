#!/bin/bash
# 위험 비용 경로 재학습 (Claude 작성, 2026-12-01): 귀환 임무 최고 설정 + frontier_risk_cost=5
#  PPO: 기존 귀환 PPO(fashmh, launch_ret1.sh)와 같은 설정 + 위험 비용 5, 처음부터 300만 (태그 fashmhr5)
#  DQN: 귀환 개선 DQN(fashmhn3kb, launch_ret2.sh: 출발점 행동 가리기 + 점수 비례 탐험 + 3스텝 수익) + 위험 비용 5,
#       처음부터 300만 (태그 fashmhn3kbr5)
# 기존 결과 폴더는 건드리지 않음 (새 태그 폴더). 6개를 3분 간격으로 동시에 시작
# 사용: bash 실험결과/launch_ret4.sh
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # cqb_drone/실험결과
MAP=random20_ret_r2
KW=start_outside=1,return_home=1,home_action=1,return_no_revisit=1,return_no_reveal=1,frontier_action=1,safety_shield=1,enemy_memory=20
for S in 0 1 2; do
  SEED=$S bash "$SP/run_one.sh" ret4_ppo_s$S ppo $MAP fashmhr5 $KW,frontier_risk_cost=5 &
  sleep 180
done
for S in 0 1 2; do
  SEED=$S bash "$SP/run_one.sh" ret4_dqn_s$S dqn $MAP fashmhn3kbr5 $KW,home_only_returning=1,frontier_risk_cost=5 \
      --dqn-n-steps 3 --home-mask 1 --dqn-boltzmann 1 &
  sleep 180
done
wait
echo "$(date '+%m-%d %H:%M:%S') 위험 비용 경로 재학습 6개 모두 종료"
