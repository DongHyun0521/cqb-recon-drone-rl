#!/bin/bash
# 같은 학습량 비교용 900만 이어 학습 (Claude 작성, 2026-12-03 00:4x, 사용자 "응, 시작해")
#  사용자 지적: PPO와 DQN을 비교하려면 학습량이 같아야 함 → 둘 다 900만까지 이어 학습
#  PPO: 위험 비용 PPO(fashmhr5, 300만) final_model → 900만 (태그 fashmhr5k9). 600만 체크포인트는 DQN 600만(k6)과 비교용
#  DQN: 600만 DQN(fashmhn3kbr5k6) final_model → 900만 (태그 fashmhn3kbr5k9). 설정은 launch_ret5.sh와 같음
#  기존 폴더는 건드리지 않음. 6개를 3분 간격으로 시작
# 사용: bash 실험결과/launch_ret8.sh >> 실험결과/seed_state/launch_ret8.log 2>&1
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # cqb_drone/실험결과
MAP=random20_ret_r2
KW=start_outside=1,return_home=1,home_action=1,return_no_revisit=1,return_no_reveal=1,frontier_action=1,safety_shield=1,enemy_memory=20
(
  for S in 0 1 2; do
    INIT=models/dqn_${MAP}_cnn_ego_fashmhn3kbr5k6_s$S/final_model
    CK_INIT=$INIT CK_RES=1 SEED=$S bash "$SP/run_one.sh" ret8_dqn_s$S dqn $MAP fashmhn3kbr5k9 $KW,home_only_returning=1,frontier_risk_cost=5 \
        --dqn-n-steps 3 --home-mask 1 --dqn-boltzmann 1 --init-model $INIT --resume --timesteps 9000000 &
    sleep 180
  done
  wait
  echo "$(date '+%m-%d %H:%M:%S') DQN 900만 이어 학습 3개 종료"
) &
sleep 540
(
  for S in 0 1 2; do
    INIT=models/ppo_${MAP}_cnn_ego_fashmhr5_s$S/final_model
    CK_INIT=$INIT CK_RES=1 SEED=$S bash "$SP/run_one.sh" ret8_ppo_s$S ppo $MAP fashmhr5k9 $KW,frontier_risk_cost=5 \
        --init-model $INIT --resume --timesteps 9000000 &
    sleep 180
  done
  wait
  echo "$(date '+%m-%d %H:%M:%S') PPO 900만 이어 학습 3개 종료"
) &
wait
echo "$(date '+%m-%d %H:%M:%S') 900만 이어 학습 6개 모두 종료"
