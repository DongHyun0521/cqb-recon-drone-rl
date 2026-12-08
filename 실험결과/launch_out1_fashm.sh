#!/bin/bash
# 확장 1번(창문 + 실외 출발) PPO, DQN과 같은 행동(fashm: 조심 이동·대기 없음) (Claude 작성, 2026-11-28)
# 목적: 행동까지 같은 조건의 PPO vs DQN 비교 + 조심 이동·대기 효과(fashmcw 77.7%와 비교)
# 사용: bash 실험결과/launch_out1_fashm.sh
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # cqb_drone/실험결과
MAP=random20_ret_r2
KW=start_outside=1,frontier_action=1,safety_shield=1,enemy_memory=20
SEED=0 bash "$SP/run_one.sh" out1f_ppo_s0 ppo $MAP fashm $KW &
sleep 240
SEED=1 bash "$SP/run_one.sh" out1f_ppo_s1 ppo $MAP fashm $KW &
sleep 240
SEED=2 bash "$SP/run_one.sh" out1f_ppo_s2 ppo $MAP fashm $KW &
wait
echo "$(date '+%m-%d %H:%M:%S') 확장 1번 PPO fashm 3개 모두 종료"
