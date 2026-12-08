"""20×20 동적 맵 점검: 규격, 생성 시간, 무작위 정책 기준선, 환경 속도."""
import sys
import time

sys.path.insert(0, ".")
import numpy as np  # noqa: E402
from gymnasium.utils.env_checker import check_env  # noqa: E402

from envs import CQBEnv  # noqa: E402

KW = dict(map_name="random20_dyn", obs_mode="ego", sensor_radius=3, noise_detect=True, block_corners=True,
          obs_uint8=True, max_steps=600)
env = CQBEnv(**KW)
check_env(env, skip_render_check=True)
obs, _ = env.reset(seed=0)
print("check_env 통과 | 관측", obs.shape, obs.dtype, "| 탐색 대상 칸", env.n_explorable,
      "| 적", [(e.kind, e.pos) for e in env.enemies])

t = time.time()
tries = []
for s in range(60):
    env.reset(seed=s)
    tries.append(env.generation_tries)
dt = time.time() - t
print(f"맵 생성: 평균 {np.mean(tries):.1f}번 시도 (최대 {max(tries)}), reset 1회 평균 {dt / 60 * 1000:.0f}ms")

rng = np.random.default_rng(0)
rows, steps, t = [], 0, time.time()
for ep in range(40):
    env.reset(seed=1000 + ep)
    done = False
    while not done:
        _, _, te, tr, info = env.step(int(rng.integers(4)))
        steps += 1
        done = te or tr
    rows.append((info["explore_ratio"], info["success"], info["shot_down"], tr, info["detections"]))
dt = time.time() - t
a = np.array(rows, float)
print(f"무작위 정책 40회: 탐색률 {a[:, 0].mean():.0%} | 성공 {a[:, 1].mean():.0%} | 격추 {a[:, 2].mean():.0%} | "
      f"시간초과 {a[:, 3].mean():.0%} | 발각 평균 {a[:, 4].mean():.1f}회")
print(f"환경 속도: {steps / dt:.0f} steps/s (reset 포함, 무작위 행동)")
