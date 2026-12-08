"""맵 크기별로 적이 위협하는 면적 비율 계산 (학습 없이 맵만 생성).
- 현재 감시: 처음 시점의 시야 원뿔
- 감시 가능: 회전 · 순찰까지 포함해 언젠가 볼 수 있는 칸
- 소음 구역: 적 위치 · 순찰 경로 주변 8칸"""
import sys

sys.path.insert(0, ".")
import numpy as np  # noqa: E402

from envs import CQBEnv  # noqa: E402
from envs.maps import RANDOM_MAPS  # noqa: E402

KINDS = ("static", "rotate", "patrol", "patrol_scan")
RANDOM_MAPS["_t20_same"] = dict(size=20, max_depth=3, enemy_range=3, n_enemies=(1, 2), kinds=KINDS)
RANDOM_MAPS["_t20_dense"] = dict(size=20, max_depth=3, enemy_range=3, n_enemies=(2, 4), kinds=KINDS)

for name, label in (("random10_dyn", "10×10, 적 1~2명"), ("_t20_same", "20×20, 적 1~2명 (같은 수)"),
                    ("_t20_dense", "20×20, 적 2~4명")):
    env = CQBEnv(map_name=name, sensor_radius=3, noise_detect=True)
    now, cover, noise, rooms = [], [], [], []
    for seed in range(150):
        env.reset(seed=seed)
        n = env.n_explorable
        explorable = {(x, y) for y in range(env.height) for x in range(env.width) if env.explorable[y, x]}
        enemy_cells = env.enemy_pos | env.path_cells
        zone = {(x + dx, y + dy) for x, y in enemy_cells for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
        now.append(len(env.danger & explorable) / n)
        cover.append(len(env._coverage() & explorable) / n)
        noise.append(len(zone & explorable) / n)
    print(f"{label:24s} 현재 감시 {np.mean(now):5.1%} | 감시 가능 {np.mean(cover):5.1%} | 소음 구역 {np.mean(noise):5.1%}"
          f" | 탐색 대상 칸 {n}")
