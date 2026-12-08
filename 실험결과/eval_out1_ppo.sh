#!/bin/bash
# 확장 1번 PPO 최종 평가 (Claude 작성, 2026-11-28): 시드 0·1·2 final/best_model, 확률적 100판 (실내 1번 87.3%와 같은 방식)
# 사용: bash 실험결과/eval_out1_ppo.sh [태그(기본 fashmcw)]  → 결과 실험결과/ev_out1_ppo[_태그]_s*.txt
T=${1:-fashmcw}
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
SUF=""; [ "$T" != "fashmcw" ] && SUF="_$T"
for S in 0 1 2; do
  F=models/ppo_random20_ret_r2_cnn_ego_${T}_s$S
  { $P "$SP/out1_ckpt_diag.py" $F ppo final_model 100 stoch
    $P "$SP/out1_ckpt_diag.py" $F ppo best_model 100 stoch
  } > "$SP/ev_out1_ppo${SUF}_s$S.txt" 2>&1 &
done
wait
cat "$SP"/ev_out1_ppo${SUF}_s*.txt
