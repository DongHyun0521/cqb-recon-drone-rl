"""귀환 맵에서 (1) 방마다 창문 · 정문이 있는지, (2) 건물 밖에서만 돌아다녀도 내부를 얼마나 볼 수 있는지."""
import sys

sys.path.insert(0, ".")
from collections import deque  # noqa: E402

import numpy as np  # noqa: E402

from envs import CQBEnv  # noqa: E402
from envs.maps import DOOR_OPEN, EMPTY, OUTSIDE, WINDOW_CLOSED, WINDOW_OPEN  # noqa: E402

for name in ("random20_ret",):
    env = CQBEnv(map_name=name, obs_mode="ego", sensor_radius=3, noise_detect=True, block_corners=True,
                 return_home=True)
    with_window, total_rooms, outside_ratio = 0, 0, []
    for seed in range(100):
        env.reset(seed=seed)
        g = env.grid
        # (1) 방 = 빈 칸이 이어진 덩어리 (문 · 틈 · 벽으로 나뉨)
        seen = np.zeros_like(g, dtype=bool)
        for y in range(env.height):
            for x in range(env.width):
                if g[y, x] != EMPTY or seen[y, x]:
                    continue
                total_rooms += 1
                has_opening = False
                q = deque([(x, y)])
                seen[y, x] = True
                while q:
                    cx, cy = q.popleft()
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx, ny = cx + dx, cy + dy
                        t = g[ny, nx]
                        if t in (WINDOW_OPEN, WINDOW_CLOSED) or (t == DOOR_OPEN and OUTSIDE in
                                                                (g[ny + 1, nx] if ny + 1 < env.height else -1,
                                                                 g[ny - 1, nx], g[ny, nx + 1] if nx + 1 < env.width else -1,
                                                                 g[ny, nx - 1])):
                            has_opening = True
                        if t == EMPTY and not seen[ny, nx]:
                            seen[ny, nx] = True
                            q.append((nx, ny))
                with_window += has_opening
        # (2) 실외 칸에서만 센서를 켰을 때 보이는 내부 비율
        vis = np.zeros_like(env.explorable)
        for y in range(env.height):
            for x in range(env.width):
                if g[y, x] == OUTSIDE:
                    for vx, vy in env._visible_cells((x, y)):
                        vis[vy, vx] = True
        outside_ratio.append((vis & env.explorable).sum() / env.n_explorable)
    print(f"{name}: 방 {total_rooms}개 중 바깥 창문/정문이 있는 방 {with_window / total_rooms:.0%} | "
          f"밖에서만 볼 수 있는 내부 비율 평균 {np.mean(outside_ratio):.0%} (최대 {np.max(outside_ratio):.0%})")
