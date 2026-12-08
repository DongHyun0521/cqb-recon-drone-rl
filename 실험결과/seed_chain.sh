#!/bin/bash
# 시드 0과 똑같은 커리큘럼을 다른 시드로 처음부터 반복
# 사용: bash seed_chain.sh <ppo|dqn> <시드>
# 단계: 적 0명 300만(처음부터) → 600만까지 이어학습 → 적 1~2명 300만 → 적 2~4명 300만
# 각 단계 첫 체크포인트에서 갱신 횟수를 확인하고, 이상하면 즉시 중단
A=$1; SEED=$2
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # 이 스크립트가 있는 폴더 (cqb_drone/실험결과)
ST="$SP/seed_state"; mkdir -p "$ST"
cd "$SP/.." || exit 1  # cqb_drone 폴더
export PYTHONIOENCODING=utf-8
P=./.venv/Scripts/python.exe
KW="sensor_radius=3,noise_detect=1,block_corners=1,obs_uint8=1,shot_delay=1,noise_aim=1,max_steps=800,target_relative=1,target_explore=0.95,min_safe_explore=0.9,shot_remaining_penalty=1"
COMMON="--net cnn --obs ego --device cuda --seed $SEED --env-kw $KW --tag r2 --eval-freq 100000 --eval-episodes 20"
F0=models/${A}_random20_r2_e0_cnn_ego_r2_s$SEED
F1=models/${A}_random20_r2_e1_cnn_ego_r2_s$SEED
F2=models/${A}_random20_r2_cnn_ego_r2_s$SEED
STATUS="$ST/status_${A}_s$SEED.txt"
say() { echo "$(date '+%m-%d %H:%M:%S') [$A s$SEED] $*" | tee -a "$STATUS"; }

# run_stage <단계 이름> <저장 폴더> <시작 모델 또는 -> <이어학습 1|0> <train.py 인자...>
run_stage() {
    local name=$1 folder=$2 init=$3 resume=$4; shift 4
    local done_mark="$ST/done_${A}_s${SEED}_$name" start_mark="$ST/start_${A}_s${SEED}_$name"
    if [ -f "$done_mark" ]; then say "$name 이미 끝남, 건너뜀"; return 0; fi
    local log=logs/run_${A}_r2_20${name}_s$SEED.txt
    touch "$start_mark"
    say "$name 시작 (로그 $log)"
    $P train.py "$@" > "$log" 2>&1 &
    local pid=$! checked=0 ck
    while kill -0 $pid 2>/dev/null; do
        if [ $checked = 0 ]; then
            ck=$(find "$folder/checkpoints" -name 'ckpt_*.zip' -newer "$start_mark" 2>/dev/null | head -1)
            if [ -n "$ck" ]; then
                sleep 10
                if $P "$SP/check_updates.py" $A "$ck" "$init" $resume "$start_mark" >> "$STATUS" 2>&1; then
                    say "$name 첫 체크포인트 확인: 정상"
                else
                    say "$name 첫 체크포인트 확인: 이상 → 학습 중단"; kill $pid; exit 1
                fi
                checked=1
            fi
        fi
        sleep 20
    done
    if ! wait $pid; then say "$name 학습 프로그램 오류로 종료 → 중단 (로그 확인)"; exit 1; fi
    touch "$done_mark"; say "$name 끝"
}

DQN0=""; EPS=""
if [ "$A" = dqn ]; then DQN0="--dqn-lr 5e-5 --dqn-target-update 10000"; EPS="--eps-start 0.3"; fi

run_stage e0 "$F0" - 0 --algo $A --map random20_r2_e0 --timesteps 3000000 $DQN0 $COMMON
if [ ! -f "$F0/final_model_3m.zip" ]; then   # 시드 0과 같게 300만 시점 모델을 따로 보관
    cp -n "$F0/final_model.zip" "$F0/final_model_3m.zip"; cp -n "$F0/best_model.zip" "$F0/best_model_3m.zip"
    cp -n "$F0/evaluations.npz" "$F0/evaluations_3m.npz"; say "300만 시점 모델 보관"
fi
run_stage e0_resume "$F0" "$F0/final_model_3m.zip" 1 --algo $A --map random20_r2_e0 --timesteps 6000000 \
    --init-model "$F0/final_model_3m.zip" --resume $COMMON
run_stage e1 "$F1" "$F0/final_model.zip" 0 --algo $A --map random20_r2_e1 --timesteps 3000000 \
    --init-model "$F0/final_model.zip" $EPS $COMMON
run_stage e24 "$F2" "$F1/final_model.zip" 0 --algo $A --map random20_r2 --timesteps 3000000 \
    --init-model "$F1/final_model.zip" $EPS $COMMON
say "전체 단계 완료"
