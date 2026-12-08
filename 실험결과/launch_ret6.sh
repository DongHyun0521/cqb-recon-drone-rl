#!/bin/bash
# '숨기' 행동 추가 재학습 (Claude 작성, 2026-12-02, 사용자 "3번도 시작하고"): launch_ret4.sh 설정 + hide_action=1
#  PPO: fashmhr5 + 숨기 → 태그 fashmhr5h, 처음부터 300만
#  DQN: fashmhn3kbr5 + 숨기 → 태그 fashmhn3kbr5h, 처음부터 300만 (숨기는 출발점 행동 바로 앞 번호라 home_mask 그대로 동작)
# 기존 결과 폴더는 건드리지 않음 (새 태그 폴더). 6개를 3분 간격으로 동시에 시작
# 사용: bash 실험결과/launch_ret6.sh >> 실험결과/seed_state/launch_ret6.log 2>&1
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # cqb_drone/실험결과
MAP=random20_ret_r2
KW=start_outside=1,return_home=1,home_action=1,return_no_revisit=1,return_no_reveal=1,frontier_action=1,safety_shield=1,enemy_memory=20,frontier_risk_cost=5,hide_action=1
for S in 0 1 2; do
  SEED=$S bash "$SP/run_one.sh" ret6_ppo_s$S ppo $MAP fashmhr5h $KW &
  sleep 180
done
for S in 0 1 2; do
  SEED=$S bash "$SP/run_one.sh" ret6_dqn_s$S dqn $MAP fashmhn3kbr5h $KW,home_only_returning=1 \
      --dqn-n-steps 3 --home-mask 1 --dqn-boltzmann 1 &
  sleep 180
done
wait
echo "$(date '+%m-%d %H:%M:%S') 숨기 행동 재학습 6개 모두 종료"
