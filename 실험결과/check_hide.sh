#!/bin/bash
# '숨기' 행동 검사 (Claude 작성, 2026-12-02): ① 끈 상태 기존과 같은지(규칙 73%, PPO s0 82%여야 함)
# ② 켠 상태 무작위 드론 30판 오류 없는지 ③ 규칙 드론+숨기 100판 → 실험결과/ev_hide_*.txt
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SP/.." || exit 1
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
PF=models/ppo_random20_ret_r2_cnn_ego_fashmhr5_s0
$P "$SP/ret_diag.py" $PF rule - 100 none > "$SP/ev_hide_off_rule.txt" 2>&1 &
$P "$SP/ret_diag.py" $PF ppo final_model 100 stochm > "$SP/ev_hide_off_ppo.txt" 2>&1 &
EXTRA=hide_action=1 $P "$SP/ret_diag.py" $PF random - 30 none > "$SP/ev_hide_random.txt" 2>&1 &
EXTRA=hide_action=1 $P "$SP/ret_diag.py" $PF rulehide - 100 none > "$SP/ev_hide_rule.txt" 2>&1 &
wait
cat "$SP"/ev_hide_*.txt | grep -v -i warn
