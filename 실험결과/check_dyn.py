"""동적 적 동작 확인: 순찰 · 수색형 적이 있는 맵에서 몇 스텝 동안 위치/방향/감시 구역 크기를 출력."""
import sys

sys.path.insert(0, ".")
from envs import CQBEnv  # noqa: E402

env = CQBEnv(map_name="random10_dyn", render_mode="ansi")
shown = set()
for seed in range(200):
    env.reset(seed=seed)
    kinds = {e.kind for e in env.enemies}
    want = next((k for k in ("patrol", "patrol_scan", "rotate") if k in kinds and k not in shown), None)
    if want is None:
        continue
    shown.add(want)
    e = next(x for x in env.enemies if x.kind == want)
    print(f"=== seed {seed}: {want}, path={e.path}, period={e.period}")
    for t in range(9):
        print(f"  t={env.steps}: pos={e.pos} facing={e.facing} watched={len(env.enemy_views[env.enemies.index(e)])}칸"
              f" known={env.enemies.index(e) in env.known_enemies}")
        _, _, term, trunc, info = env.step(0 if t % 2 else 2)   # 위아래로 왔다 갔다 (적 움직임 관찰용)
        if term or trunc:
            print("  종료:", info)
            break
    if len(shown) == 3:
        break
print(env.render())
