#!/bin/bash
# 시드 학습 상태 파일에 새 확인 결과·중단·완료 줄이 생기면 새로 생긴 줄만 출력하고 끝남 (한 번 알림용)
cd "$(dirname "${BASH_SOURCE[0]}")/seed_state" || exit 1
PAT="확인|중단|완료|오류"
snap() { cat status_*.txt | sort; }
snap > .before
while true; do
    if [ -n "$(snap | comm -13 .before - | grep -E "$PAT")" ]; then
        sleep 30; snap | comm -13 .before -; exit 0
    fi
    sleep 30
done
