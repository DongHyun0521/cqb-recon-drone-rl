#!/bin/bash
# DQN 4번 '벽 행동 가리기' 학습 4개를 4분 간격으로 시작하고 모두 끝날 때까지 기다림 (Claude 작성, 2026-11-27)
# 사용: bash 실험결과/launch_fashmn3w.sh   (어느 폴더에서 실행해도 됨)
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # cqb_drone/실험결과
KW=frontier_action=1,safety_shield=1,enemy_memory=20
SEED=0 bash "$SP/run_one.sh" fashmn3w_dqn_s0 dqn random20_r2 fashmn3w $KW --dqn-n-steps 3 --dqn-mask-walls 1 &
sleep 240
SEED=1 bash "$SP/run_one.sh" fashmn3w_dqn_s1 dqn random20_r2 fashmn3w $KW --dqn-n-steps 3 --dqn-mask-walls 1 &
sleep 240
SEED=2 bash "$SP/run_one.sh" fashmn3w_dqn_s2 dqn random20_r2 fashmn3w $KW --dqn-n-steps 3 --dqn-mask-walls 1 &
sleep 240
SEED=0 bash "$SP/run_one.sh" fashmn3wdd_dqn_s0 dqn random20_r2 fashmn3wdd $KW --dqn-n-steps 3 --dqn-mask-walls 1 --dqn-dueling 1 --dqn-double 1 &
wait
echo "$(date '+%m-%d %H:%M:%S') 4개 학습 모두 종료"
