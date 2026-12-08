"""근접 발각 규칙 시나리오 테스트 (basic10 맵: 적 (8,1) 서쪽 감시)."""
import sys

sys.path.insert(0, ".")
from envs import CQBEnv  # noqa: E402

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3


def run(case, actions, start):
    env = CQBEnv(map_name="basic10", noise_detect=True)
    env.reset(seed=0)
    env.agent = start
    e = env.enemies[0]
    print(f"--- {case}: 시작 {start}, 적 {e.pos} {e.facing}")
    for a in actions:
        _, r, term, trunc, info = env.step(a)
        print(f"  행동 {['상','우','하','좌'][a]} → 드론 {env.agent}, 적 방향 {e.facing}, 경계 {e.alerted}, "
              f"발각 {info['detections']}, 격추 {info['shot_down']}")
        if term or trunc:
            break


# 적 (8,1) 바로 아래 (8,3)에서 위로 → (8,2)는 8칸 안 → 발각. 다음 스텝에 그대로 있으면(벽 쪽 충돌) 격추
run("8칸 안에 머묾", [UP, RIGHT], start=(8, 3))
# 발각된 뒤 바로 아래로 빠져나감 → 적이 남쪽을 돌아봄 → 드론이 (8,3)이면 시야(원뿔) 안 → 격추
run("한 칸만 물러남", [UP, DOWN], start=(8, 3))
# 대각선 (7,2)로 접근 후 왼쪽 아래로 빠짐
run("대각선 접근 후 이탈", [LEFT, DOWN, DOWN], start=(8, 2 + 1) if False else (7, 3))
# 소음 규칙 끔: 같은 이동이라도 발각 없음 (기존 동작)
env = CQBEnv(map_name="basic10")
env.reset(seed=0)
env.agent = (8, 3)
_, _, term, _, info = env.step(UP)
_, _, term, _, info = env.step(RIGHT)
print("--- 소음 규칙 끔:", info["detections"], "발각,", "격추" if info["shot_down"] else "생존")
