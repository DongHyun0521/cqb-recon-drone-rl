#!/bin/bash
# 최종 모델 1000판 평가 (Claude 작성, 2026-12-04 01시, 사용자 "둘 다 시작해")
#  PPO fashmhr5 s0~4 (stochm), DQN fashmhn3kbr5 s0~4 (soft1m), 규칙 드론 — 시드 10000~10999 (앞 100판은 기존 평가와 같은 판)
#  학습 없음. 컴퓨터를 덜 잡아먹게 PPO 5개 → DQN 5개 + 규칙 드론 순서로 나눠 돌림
#  결과 → 실험결과/ev_1000_{ppo,dqn}_s*.txt, ev_1000_rule.txt
# 사용: bash 실험결과/eval_1000.sh >> 실험결과/seed_state/eval_1000.log 2>&1
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAP=random20_ret_r2
P=./.venv/Scripts/python.exe
cd "$SP/.." && export PYTHONIOENCODING=utf-8
echo "$(date '+%m-%d %H:%M:%S') PPO 1000판 평가 시작"
for S in 0 1 2 3 4; do
  $P "$SP/ret_diag.py" models/ppo_${MAP}_cnn_ego_fashmhr5_s$S ppo final_model 1000 stochm > "$SP/ev_1000_ppo_s$S.txt" 2>&1 &
done
wait
echo "$(date '+%m-%d %H:%M:%S') DQN·규칙 드론 1000판 평가 시작"
for S in 0 1 2 3 4; do
  $P "$SP/ret_diag.py" models/dqn_${MAP}_cnn_ego_fashmhn3kbr5_s$S dqn final_model 1000 soft1m > "$SP/ev_1000_dqn_s$S.txt" 2>&1 &
done
$P "$SP/ret_diag.py" models/ppo_${MAP}_cnn_ego_fashmhr5_s0 rule - 1000 none >"$SP/ev_1000_rule.txt" 2>&1 &
wait
echo "$(date '+%m-%d %H:%M:%S') 1000판 평가 모두 종료"
