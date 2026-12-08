#!/bin/bash
# 재방문 벌점 끈 PPO (Claude 작성, 2026-12-04 01시, 사용자 "둘 다 시작해")
#  사용자 질문 "같은 칸 3번째 이상은 벌점을 줄 필요가 있을까?" 검증용
#  launch_ret4.sh/ret9의 PPO fashmhr5와 완전히 같은 설정 + r_revisit=0 만 다름, 시드 0·1·2, 처음부터 300만
#  끝나면 eval_final.sh와 같은 방식(stochm 100판)으로 평가 → 실험결과/ev_ret10_ppo_s{0,1,2}.txt
# 사용: bash 실험결과/launch_ret10.sh >> 실험결과/seed_state/launch_ret10.log 2>&1
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # cqb_drone/실험결과
MAP=random20_ret_r2
KW=start_outside=1,return_home=1,home_action=1,return_no_revisit=1,return_no_reveal=1,frontier_action=1,safety_shield=1,enemy_memory=20
P=./.venv/Scripts/python.exe
for S in 0 1 2; do
  SEED=$S bash "$SP/run_one.sh" ret10_ppo_s$S ppo $MAP fashmhr5nr $KW,frontier_risk_cost=5,r_revisit=0 &
  sleep 180
done
wait
echo "$(date '+%m-%d %H:%M:%S') 재방문 벌점 끈 PPO 학습 종료 → 평가 시작"
cd "$SP/.." && export PYTHONIOENCODING=utf-8
for S in 0 1 2; do
  $P "$SP/ret_diag.py" models/ppo_${MAP}_cnn_ego_fashmhr5nr_s$S ppo final_model 100 stochm > "$SP/ev_ret10_ppo_s$S.txt" 2>&1 &
done
wait
echo "$(date '+%m-%d %H:%M:%S') 재방문 벌점 끈 PPO 학습·평가 모두 종료"
