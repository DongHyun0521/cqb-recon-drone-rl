"""센서 시야가 벽을 뚫는지 검사.
시야선이 대각선으로 지나갈 때, 양옆 두 칸이 모두 벽(모서리)이면 '벽 모서리 사이로 새는 시야'로 본다."""
import sys

sys.path.insert(0, ".")
from envs import CQBEnv  # noqa: E402
from envs.cqb_env import TRANSPARENT, bresenham  # noqa: E402

env = CQBEnv(map_name="random10_dyn", sensor_radius=3, noise_detect=True, block_corners=len(sys.argv) > 1)
total, leaks, example = 0, 0, None
for seed in range(200):
    env.reset(seed=seed)
    passable = [(x, y) for y in range(env.height) for x in range(env.width) if env.grid[y, x] in TRANSPARENT]
    for pos in passable[::3]:
        for x, y in env._visible_cells(pos):
            if env.grid[y, x] not in TRANSPARENT:
                continue
            total += 1
            line = bresenham(pos[0], pos[1], x, y)
            for (x0, y0), (x1, y1) in zip(line, line[1:]):
                if x0 != x1 and y0 != y1:     # 대각선 한 걸음
                    side_a, side_b = env.grid[y0, x1], env.grid[y1, x0]
                    if side_a not in TRANSPARENT and side_b not in TRANSPARENT:
                        leaks += 1
                        if example is None:
                            example = (seed, pos, (x, y), line)
                        break
print(f"보이는 칸 {total:,}개 중 벽 모서리 사이로 보이는 칸 {leaks:,}개 ({leaks / total:.1%})")
if example:
    seed, pos, target, line = example
    env.reset(seed=seed)
    print(f"예: seed={seed}, 드론 {pos} → 보이는 칸 {target}, 시야선 {line}")
    for y in range(env.height):
        row = ""
        for x in range(env.width):
            ch = env.layout[y][x]
            if (x, y) == pos:
                ch = "D"
            elif (x, y) == target:
                ch = "*"
            elif (x, y) in line and ch == ".":
                ch = "+"
            row += ch
        print("   ", row)
