#!/bin/bash
# DQN 확률 선택(소프트맥스) 평가 일괄 (Claude 작성, 2026-11-28) → 실험결과/softmax_<맵태그>_s*_T*.txt
# 사용: bash 실험결과/run_softmax.sh <모델 폴더 접두어(시드 번호 앞까지)> <결과 이름> "T 목록(공백)" [판 수]
PFX=$1; NAME=$2; TS=$3; N=${4:-100}
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
for S in 0 1 2; do for T in $TS; do
  $P "$SP/dqn_softmax_eval.py" ${PFX}$S $T $N > "$SP/softmax_${NAME}_s${S}_T${T}.txt" 2>/dev/null &
done; done
wait
cat "$SP"/softmax_${NAME}_s*_T*.txt
