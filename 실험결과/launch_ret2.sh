#!/bin/bash
# 귀환 개선 학습 (Claude 작성, 2026-11-30): 확장 2번(launch_ret1.sh)과 같은 맵·보상·행동 + 아래 두 가지
#  ① 탐색 중 '출발점으로 한 걸음' 가리기 (환경 home_only_returning=1 + train.py --home-mask 1, PPO·DQN 공통)
#  ② DQN만: 탐험을 '무작위 ε%' 대신 점수 비례 확률(온도 1.0 → 0.1, 앞 30%) (--dqn-boltzmann 1)
# DQN: 처음부터 300만 스텝 (태그 fashmhn3kb) / PPO: 기존 귀환 PPO(fashmh) final_model에서 600만 스텝까지 이어 학습 (태그 fashmhk6)
# 기존 결과 폴더는 건드리지 않음 (새 태그 폴더에 저장). 6개를 3분 간격으로 동시에 시작
# 사용: bash 실험결과/launch_ret2.sh
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # cqb_drone/실험결과
MAP=random20_ret_r2
KW=start_outside=1,return_home=1,home_action=1,return_no_revisit=1,return_no_reveal=1,frontier_action=1,safety_shield=1,enemy_memory=20,home_only_returning=1
for S in 0 1 2; do
  SEED=$S bash "$SP/run_one.sh" ret2_dqn_s$S dqn $MAP fashmhn3kb $KW --dqn-n-steps 3 --home-mask 1 --dqn-boltzmann 1 &
  sleep 180
done
for S in 0 1 2; do
  INIT=models/ppo_${MAP}_cnn_ego_fashmh_s$S/final_model
  CK_INIT=$INIT CK_RES=1 SEED=$S bash "$SP/run_one.sh" ret2_ppo_s$S ppo $MAP fashmhk6 $KW --home-mask 1 \
      --init-model $INIT --resume --timesteps 6000000 &
  sleep 180
done
wait
echo "$(date '+%m-%d %H:%M:%S') 귀환 개선 학습 6개 모두 종료"
