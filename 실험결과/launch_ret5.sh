#!/bin/bash
# DQN 600만 이어 학습 (Claude 작성, 2026-12-01): 위험 비용 재학습 DQN(fashmhn3kbr5) final_model에서 600만 스텝까지
# 설정은 launch_ret4.sh의 DQN과 같음. 새 태그 fashmhn3kbr5k6 (기존 폴더는 건드리지 않음). 3개를 3분 간격으로 시작
# 사용: bash 실험결과/launch_ret5.sh
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # cqb_drone/실험결과
MAP=random20_ret_r2
KW=start_outside=1,return_home=1,home_action=1,return_no_revisit=1,return_no_reveal=1,frontier_action=1,safety_shield=1,enemy_memory=20,home_only_returning=1,frontier_risk_cost=5
for S in 0 1 2; do
  INIT=models/dqn_${MAP}_cnn_ego_fashmhn3kbr5_s$S/final_model
  CK_INIT=$INIT CK_RES=1 SEED=$S bash "$SP/run_one.sh" ret5_dqn_s$S dqn $MAP fashmhn3kbr5k6 $KW \
      --dqn-n-steps 3 --home-mask 1 --dqn-boltzmann 1 --init-model $INIT --resume --timesteps 6000000 &
  sleep 180
done
wait
echo "$(date '+%m-%d %H:%M:%S') DQN 600만 이어 학습 3개 모두 종료"
