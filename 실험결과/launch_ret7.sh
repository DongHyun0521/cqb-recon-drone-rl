#!/bin/bash
# 격추 벌점 강화 PPO 재학습 (Claude 작성, 2026-12-02, 사용자 "격추 벌점을 올려 PPO 재학습 바로 시작해")
#  사용자 생각: 실제 상황에서는 느려도 격추되지 않는 것이 더 중요 (드론을 여러 대 들고 다니지 않음)
#  launch_ret6.sh의 PPO(fashmhr5h: 위험 비용 5 + 숨기) + r_shot -15 → -50 (격추가 시간초과의 약 2배 손해)
#  태그 fashmhr5hs50, 처음부터 300만, PPO만 3개 (기존 폴더는 건드리지 않음)
# 사용: bash 실험결과/launch_ret7.sh >> 실험결과/seed_state/launch_ret7.log 2>&1
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # cqb_drone/실험결과
MAP=random20_ret_r2
KW=start_outside=1,return_home=1,home_action=1,return_no_revisit=1,return_no_reveal=1,frontier_action=1,safety_shield=1,enemy_memory=20,frontier_risk_cost=5,hide_action=1,r_shot=-50.0
for S in 0 1 2; do
  SEED=$S bash "$SP/run_one.sh" ret7_ppo_s$S ppo $MAP fashmhr5hs50 $KW &
  sleep 180
done
wait
echo "$(date '+%m-%d %H:%M:%S') 격추 벌점 강화 PPO 재학습 3개 모두 종료"
