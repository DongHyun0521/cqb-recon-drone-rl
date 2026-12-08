#!/bin/bash
# 최종 비교 시드 추가 3개 → 5개 (Claude 작성, 2026-12-03 18시, 사용자 "시드 2개 추가해서 학습 바로 시작하자")
#  launch_ret4.sh와 완전히 같은 설정으로 시드 3·4만 새로 학습 (PPO fashmhr5, DQN fashmhn3kbr5, 처음부터 300만)
#  각 알고리즘이 끝나면 eval_final.sh와 같은 방식으로 바로 평가 → 실험결과/ev_final_{ppo,dqn}_s{3,4}.txt
#  기존 시드 0~2 폴더는 건드리지 않음
# 사용: bash 실험결과/launch_ret9.sh >> 실험결과/seed_state/launch_ret9.log 2>&1
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # cqb_drone/실험결과
MAP=random20_ret_r2
KW=start_outside=1,return_home=1,home_action=1,return_no_revisit=1,return_no_reveal=1,frontier_action=1,safety_shield=1,enemy_memory=20
P=./.venv/Scripts/python.exe
(
  for S in 3 4; do
    SEED=$S bash "$SP/run_one.sh" ret9_dqn_s$S dqn $MAP fashmhn3kbr5 $KW,home_only_returning=1,frontier_risk_cost=5 \
        --dqn-n-steps 3 --home-mask 1 --dqn-boltzmann 1 &
    sleep 180
  done
  wait
  echo "$(date '+%m-%d %H:%M:%S') DQN 시드 3·4 학습 종료 → 평가 시작"
  cd "$SP/.." && export PYTHONIOENCODING=utf-8
  for S in 3 4; do
    { $P "$SP/ret_diag.py" models/dqn_${MAP}_cnn_ego_fashmhn3kbr5_s$S dqn final_model 100 soft1m
      $P "$SP/ret_diag.py" models/dqn_${MAP}_cnn_ego_fashmhn3kbr5_s$S dqn final_model 100 eps10m
    } > "$SP/ev_final_dqn_s$S.txt" 2>&1 &
  done
  wait
  echo "$(date '+%m-%d %H:%M:%S') DQN 시드 3·4 평가 종료"
) &
sleep 360
(
  for S in 3 4; do
    SEED=$S bash "$SP/run_one.sh" ret9_ppo_s$S ppo $MAP fashmhr5 $KW,frontier_risk_cost=5 &
    sleep 180
  done
  wait
  echo "$(date '+%m-%d %H:%M:%S') PPO 시드 3·4 학습 종료 → 평가 시작"
  cd "$SP/.." && export PYTHONIOENCODING=utf-8
  for S in 3 4; do
    $P "$SP/ret_diag.py" models/ppo_${MAP}_cnn_ego_fashmhr5_s$S ppo final_model 100 stochm > "$SP/ev_final_ppo_s$S.txt" 2>&1 &
  done
  wait
  echo "$(date '+%m-%d %H:%M:%S') PPO 시드 3·4 평가 종료"
) &
wait
echo "$(date '+%m-%d %H:%M:%S') 시드 추가 학습·평가 모두 종료"
