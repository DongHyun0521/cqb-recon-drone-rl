#!/bin/bash
# 시험 학습 1개 실행 + 첫 체크포인트 갱신 확인 (이상하면 중단)
# 사용: bash run_one.sh <이름> <ppo|dqn> <맵> <태그> <추가 환경 설정(없으면 -)> [train.py 추가 인자...]
NAME=$1; A=$2; MAP=$3; TAG=$4; XKW=$5; shift 5; SEED=${SEED:-0}
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # 이 스크립트가 있는 폴더 (cqb_drone/실험결과)
ST="$SP/seed_state"; STATUS="$ST/status_$NAME.txt"
cd "$SP/.." || exit 1  # cqb_drone 폴더
export PYTHONIOENCODING=utf-8; P=./.venv/Scripts/python.exe
KW="sensor_radius=3,noise_detect=1,block_corners=1,obs_uint8=1,shot_delay=1,noise_aim=1,max_steps=800,target_relative=1,target_explore=0.95,min_safe_explore=0.9,shot_remaining_penalty=1"
[ "$XKW" != "-" ] && KW="$KW,$XKW"
DQN0=""; [ "$A" = dqn ] && DQN0="--dqn-lr 5e-5 --dqn-target-update 10000"
F=models/${A}_${MAP}_cnn_ego_${TAG}_s$SEED; LOG=logs/run_${A}_${TAG}_${MAP}_s$SEED.txt
say() { echo "$(date '+%m-%d %H:%M:%S') [$NAME] $*" | tee -a "$STATUS"; }
touch "$ST/start_$NAME"; say "시작 (로그 $LOG, 폴더 $F)"
$P train.py --algo $A --map $MAP --timesteps 3000000 --net cnn --obs ego --device cuda --seed $SEED \
    --env-kw $KW --tag $TAG --eval-freq 100000 --eval-episodes 20 $DQN0 "$@" > "$LOG" 2>&1 &
pid=$!; checked=0
while kill -0 $pid 2>/dev/null; do
    if [ $checked = 0 ]; then
        ck=$(find "$F/checkpoints" -name 'ckpt_*.zip' -newer "$ST/start_$NAME" 2>/dev/null | head -1)
        if [ -n "$ck" ]; then
            sleep 10
            # 이어 학습이면 CK_INIT=<시작 모델> CK_RES=1 로 넘겨서 늘어난 스텝·갱신만 셈 (2026-11-30)
            if $P "$SP/check_updates.py" $A "$ck" "${CK_INIT:--}" "${CK_RES:-0}" "$ST/start_$NAME" >> "$STATUS" 2>&1; then say "첫 체크포인트 확인: 정상"
            else say "첫 체크포인트 확인: 이상 → 학습 중단"; kill $pid; exit 1; fi
            checked=1
        fi
    fi
    sleep 20
done
if ! wait $pid; then say "학습 프로그램 오류로 종료 → 중단 (로그 확인)"; exit 1; fi
say "학습 끝"
