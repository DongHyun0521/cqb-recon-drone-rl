"""조준 시간(shot_delay) 규칙 테스트 — basic10: 적 (8,1) 서쪽 감시, 감시 구역 (5,1)~(7,2), (5,3)~(5,4) 등."""
import sys

sys.path.insert(0, ".")
from envs import CQBEnv  # noqa: E402

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3


def run(case, start, actions, **kw):
    env = CQBEnv(map_name="basic10", **kw)
    env.reset(seed=0)
    env.agent = start
    print(f"--- {case} (시작 {start})")
    for a in actions:
        _, _, te, tr, info = env.step(a)
        print(f"  {['상','우','하','좌'][a]} → {env.agent}, 시야 안 {env.agent in env.danger}, 발견 {info['spotted']}, "
              f"격추 {info['shot_down']}")
        if te or tr:
            break


# (6,4)는 시야 밖, (6,3)은 시야 안
run("즉시 격추 (기존)", (6, 4), [UP])
run("조준 시간: 들어갔다 바로 나옴", (6, 4), [UP, DOWN], shot_delay=True)
run("조준 시간: 시야 안에 머묾", (6, 4), [UP, UP], shot_delay=True)
run("조준 시간: 시야 안에서 옆으로 이동", (6, 4), [UP, LEFT], shot_delay=True)
