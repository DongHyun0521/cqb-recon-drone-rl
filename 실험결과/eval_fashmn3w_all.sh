#!/bin/bash
# DQN 4번 '벽 행동 가리기' 4개 모델 평가·진단을 동시에 돌림 (Claude 작성, 2026-11-27)
# 사용: bash 실험결과/eval_fashmn3w_all.sh   (어느 폴더에서 실행해도 됨)
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # cqb_drone/실험결과
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
one() {  # $1=태그 $2=시드
    local T=$1 S=$2 F=models/dqn_random20_r2_cnn_ego_$1_s$2
    SEED=$S bash "$SP/eval_dqn_tag.sh" $T
    $P "$SP/action_share7.py" $F dqn 30 >> "$SP/ev_${T}_dqn_s$S.txt" 2>&1
    $P "$SP/shot_escape_diag.py" $F dqn 100 > "$SP/shot_escape_dqn_${T}_s$S.txt" 2>&1
    $P "$SP/greedy_diag.py" $F 30 0 > "$SP/greedy_diag_${T}_s$S.txt" 2>&1
    $P "$SP/qgap_diag.py" $F > "$SP/qgap_${T}_s$S.txt" 2>&1
    echo "$(date '+%m-%d %H:%M:%S') ${T}_s$S 평가·진단 끝"
}
one fashmn3w 0 &
one fashmn3w 1 &
one fashmn3w 2 &
one fashmn3wdd 0 &
wait
echo "$(date '+%m-%d %H:%M:%S') 4개 모두 끝"
