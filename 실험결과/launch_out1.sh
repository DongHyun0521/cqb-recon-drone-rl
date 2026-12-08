#!/bin/bash
# 확장 1번(창문 + 실외 출발) 학습 (Claude 작성, 2026-11-28)
# 맵 random20_ret_r2 + start_outside=1, 나머지는 실내 최종과 같음: PPO = 1번(fashmcw), DQN = 2번(fashmn3)
# 순서: PPO 시드 0·1·2 + DQN 시드 0을 4분 간격으로 시작 → PPO 3개가 끝나면 DQN 시드 1·2 시작 → 모두 끝날 때까지 기다림
# 사용: bash 실험결과/launch_out1.sh   (어느 폴더에서 실행해도 됨)
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # cqb_drone/실험결과
MAP=random20_ret_r2
KW_P=start_outside=1,frontier_action=1,safety_shield=1,enemy_memory=20,cautious_action=1,wait_action=1
KW_D=start_outside=1,frontier_action=1,safety_shield=1,enemy_memory=20
SEED=0 bash "$SP/run_one.sh" out1_ppo_s0 ppo $MAP fashmcw $KW_P & P0=$!
sleep 240
SEED=1 bash "$SP/run_one.sh" out1_ppo_s1 ppo $MAP fashmcw $KW_P & P1=$!
sleep 240
SEED=2 bash "$SP/run_one.sh" out1_ppo_s2 ppo $MAP fashmcw $KW_P & P2=$!
sleep 240
SEED=0 bash "$SP/run_one.sh" out1_dqn_s0 dqn $MAP fashmn3 $KW_D --dqn-n-steps 3 & D0=$!
wait $P0 $P1 $P2
echo "$(date '+%m-%d %H:%M:%S') PPO 3개 끝 → DQN 시드 1·2 시작"
SEED=1 bash "$SP/run_one.sh" out1_dqn_s1 dqn $MAP fashmn3 $KW_D --dqn-n-steps 3 &
sleep 240
SEED=2 bash "$SP/run_one.sh" out1_dqn_s2 dqn $MAP fashmn3 $KW_D --dqn-n-steps 3 &
wait
echo "$(date '+%m-%d %H:%M:%S') 확장 1번 학습 6개 모두 종료"
