"""귀환 임무 점검: 규격, 생성 통계, 귀환 단계 전환 · 성공 판정, 무작위 기준선."""
import sys

sys.path.insert(0, ".")
import numpy as np  # noqa: E402
from gymnasium.utils.env_checker import check_env  # noqa: E402

from envs import CQBEnv  # noqa: E402
from envs.cqb_env import ACTIONS  # noqa: E402

KW = dict(map_name="random12_ret", obs_mode="ego", sensor_radius=3, noise_detect=True, block_corners=True,
          obs_uint8=True, return_home=True, max_steps=400, render_mode="ansi")
env = CQBEnv(**KW)
check_env(env, skip_render_check=True)
obs, _ = env.reset(seed=0)
print("check_env 통과 | 관측", obs.shape, "| 출발점", env.start_pos, "| 탐색 대상", env.n_explorable,
      "| 최대 탐색률", f"{env.max_safe_explore():.0%}")
print(env.render())

tries = []
for s in range(100):
    env.reset(seed=s)
    tries.append(env.generation_tries)
print(f"맵 생성: 평균 {np.mean(tries):.1f}번 (최대 {max(tries)})")

# 귀환 판정 확인: 목표 탐색률을 아주 낮게 해서 바로 귀환 단계로 넘긴 뒤, 최단 거리를 따라 출발점으로 이동
env2 = CQBEnv(**{**KW, "target_explore": 0.01})
env2.reset(seed=3)
total = 0.0
for t in range(40):
    if not env2.returning:
        a = 0
    else:
        x, y = env2.agent
        a = min(ACTIONS, key=lambda k: env2.home_dist[min(max(y + ACTIONS[k][1], 0), env2.height - 1),
                                                      min(max(x + ACTIONS[k][0], 0), env2.width - 1)])
    _, r, te, tr, info = env2.step(a)
    total += r
    if te or tr:
        break
print(f"귀환 시험: {t + 1}스텝, returning={info['returning']}, 성공={info['success']}, 격추={info['shot_down']}, "
      f"누적 보상 {total:.2f}")

rng = np.random.default_rng(0)
rows = []
for ep in range(60):
    env.reset(seed=1000 + ep)
    done = False
    while not done:
        _, _, te, tr, info = env.step(int(rng.integers(4)))
        done = te or tr
    rows.append((info["explore_ratio"], info["returning"], info["success"], info["shot_down"], tr))
a = np.array(rows, float)
print(f"무작위 정책 60회: 탐색률 {a[:, 0].mean():.0%} | 귀환 단계 도달 {a[:, 1].mean():.0%} | 성공 {a[:, 2].mean():.0%} | "
      f"격추 {a[:, 3].mean():.0%} | 시간초과 {a[:, 4].mean():.0%}")
