#!/bin/bash
# 귀환 개선 효과 나누기 (Claude 작성, 2026-11-30): DQN에 '탐색 중 출발점 행동 가리기'만 켬 (점수 비례 탐험 없음, 기존 무작위 ε 탐험)
# launch_ret2.sh의 DQN(fashmhn3kb = 가리기 + 점수 비례 탐험)과 비교해 두 가지의 효과를 각각 봄. 태그 fashmhn3k, 처음부터 300만 스텝
# 사용: bash 실험결과/launch_ret3.sh
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # cqb_drone/실험결과
MAP=random20_ret_r2
KW=start_outside=1,return_home=1,home_action=1,return_no_revisit=1,return_no_reveal=1,frontier_action=1,safety_shield=1,enemy_memory=20,home_only_returning=1
for S in 0 1 2; do
  SEED=$S bash "$SP/run_one.sh" ret3_dqn_s$S dqn $MAP fashmhn3k $KW --dqn-n-steps 3 --home-mask 1 &
  sleep 180
done
wait
echo "$(date '+%m-%d %H:%M:%S') 가리기만 켠 DQN 학습 3개 모두 종료"
