#!/bin/bash
# 확장 2번(창문 + 실외 출발 + 귀환) 학습 (Claude 작성, 2026-11-28)
# 맵 random20_ret_r2 + return_home=1(탐색 95% 후 출발점 도착 = 성공), home_action=1('출발점으로 한 걸음')
# 귀환 단계에서는 재방문 벌점·새 칸 발견 보상 끔(return_no_revisit, return_no_reveal)
# PPO와 DQN 행동 같음(경계로 한 걸음 + 출발점으로 한 걸음, 조심 이동·대기 없음). DQN은 3스텝 수익(fashmn3과 같은 방식)
# 순서: PPO 시드 0·1·2 + DQN 시드 0을 4분 간격으로 시작 → PPO 3개가 끝나면 DQN 시드 1·2 시작
# 사용: bash 실험결과/launch_ret1.sh
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # cqb_drone/실험결과
MAP=random20_ret_r2
KW=start_outside=1,return_home=1,home_action=1,return_no_revisit=1,return_no_reveal=1,frontier_action=1,safety_shield=1,enemy_memory=20
SEED=0 bash "$SP/run_one.sh" ret1_ppo_s0 ppo $MAP fashmh $KW & P0=$!
sleep 240
SEED=1 bash "$SP/run_one.sh" ret1_ppo_s1 ppo $MAP fashmh $KW & P1=$!
sleep 240
SEED=2 bash "$SP/run_one.sh" ret1_ppo_s2 ppo $MAP fashmh $KW & P2=$!
sleep 240
SEED=0 bash "$SP/run_one.sh" ret1_dqn_s0 dqn $MAP fashmhn3 $KW --dqn-n-steps 3 & D0=$!
wait $P0 $P1 $P2
echo "$(date '+%m-%d %H:%M:%S') PPO 3개 끝 → DQN 시드 1·2 시작"
SEED=1 bash "$SP/run_one.sh" ret1_dqn_s1 dqn $MAP fashmhn3 $KW --dqn-n-steps 3 &
sleep 240
SEED=2 bash "$SP/run_one.sh" ret1_dqn_s2 dqn $MAP fashmhn3 $KW --dqn-n-steps 3 &
wait
echo "$(date '+%m-%d %H:%M:%S') 확장 2번(귀환) 학습 6개 모두 종료"
