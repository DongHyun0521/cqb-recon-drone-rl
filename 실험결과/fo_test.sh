#!/bin/bash
# 탐색 경계 관측 채널 시험: PPO 적 0명 300만 (시드 0, 기존 시드 0~2의 300만 시점 모델과 비교)
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # 이 스크립트가 있는 폴더 (cqb_drone/실험결과)
ST="$SP/seed_state"; STATUS="$ST/status_fo.txt"
cd "$SP/.." || exit 1  # cqb_drone 폴더
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
KW="sensor_radius=3,noise_detect=1,block_corners=1,obs_uint8=1,shot_delay=1,noise_aim=1,max_steps=800,target_relative=1,target_explore=0.95,min_safe_explore=0.9,shot_remaining_penalty=1,frontier_obs=1"
F=models/ppo_random20_r2_e0_cnn_ego_fo_s0; LOG=logs/run_ppo_fo_20e0_s0.txt
say() { echo "$(date '+%m-%d %H:%M:%S') [fo] $*" | tee -a "$STATUS"; }
touch "$ST/start_fo"; say "시작 (로그 $LOG)"
$P train.py --algo ppo --map random20_r2_e0 --timesteps 3000000 --net cnn --obs ego --device cuda --seed 0 \
    --env-kw $KW --tag fo --eval-freq 100000 --eval-episodes 20 > "$LOG" 2>&1 &
pid=$!; checked=0
while kill -0 $pid 2>/dev/null; do
    if [ $checked = 0 ]; then
        ck=$(find "$F/checkpoints" -name 'ckpt_*.zip' -newer "$ST/start_fo" 2>/dev/null | head -1)
        if [ -n "$ck" ]; then
            sleep 10
            if $P "$SP/check_updates.py" ppo "$ck" - 0 "$ST/start_fo" >> "$STATUS" 2>&1; then say "첫 체크포인트 확인: 정상"
            else say "첫 체크포인트 확인: 이상 → 학습 중단"; kill $pid; exit 1; fi
            checked=1
        fi
    fi
    sleep 20
done
if ! wait $pid; then say "학습 프로그램 오류로 종료 → 중단 (로그 확인)"; exit 1; fi
say "학습 끝"
