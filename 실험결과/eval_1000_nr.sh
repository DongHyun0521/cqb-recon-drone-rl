#!/bin/bash
# 재방문 벌점 끈 PPO(fashmhr5nr) s0~2 1000판 평가 (Claude 작성, 2026-12-04 04:30)
#  100판 결과(80/85/81)가 기존 PPO(82/81/81)와 오차 범위 안이라, 1000판으로 다시 확인. 학습 없음.
#  비교 대상: ev_1000_ppo_s0~2.txt (같은 1000판, 시드 10000~10999)
#  결과 → 실험결과/ev_1000_nr_s*.txt
# 사용: bash 실험결과/eval_1000_nr.sh >> 실험결과/seed_state/eval_1000_nr.log 2>&1
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAP=random20_ret_r2
P=./.venv/Scripts/python.exe
cd "$SP/.." && export PYTHONIOENCODING=utf-8
echo "$(date '+%m-%d %H:%M:%S') 재방문 벌점 끈 PPO 1000판 평가 시작"
for S in 0 1 2; do
  $P "$SP/ret_diag.py" models/ppo_${MAP}_cnn_ego_fashmhr5nr_s$S ppo final_model 1000 stochm > "$SP/ev_1000_nr_s$S.txt" 2>&1 &
done
wait
echo "$(date '+%m-%d %H:%M:%S') 재방문 벌점 끈 PPO 1000판 평가 종료"
