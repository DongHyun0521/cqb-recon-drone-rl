#!/bin/bash
# DQN 마지막 단계(적 2~4명) 학습이 끝나면 시드 0과 같은 방식으로 평가. 사용: bash eval_dqn_seed.sh <시드>
S=$1
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # 이 스크립트가 있는 폴더 (cqb_drone/실험결과)
cd "$SP/.." || exit 1  # cqb_drone 폴더
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
while [ ! -f "$SP/seed_state/done_dqn_s${S}_e24" ]; do sleep 30; done
F=models/dqn_random20_r2_cnn_ego_r2_s$S; O="$SP/e24_dqn_s$S"
$P "$SP/eval_run.py" $F dqn 100 > "${O}_a.txt" 2>&1
$P "$SP/dqn_eps.py" $F 0.05 100 > "${O}_b.txt" 2>&1
$P "$SP/dqn_eps.py" $F 0.1 100 > "${O}_c.txt" 2>&1
$P "$SP/diag.py" $F dqn eps0.1 same 100 > "${O}_d.txt" 2>&1
$P "$SP/q_check.py" $F final_model > "${O}_e.txt" 2>&1
echo "평가 끝: ${O}_[a-e].txt"
