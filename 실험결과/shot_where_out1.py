"""확장 1번(창문 + 실외 출발) 격추 위치 진단 (Claude 작성, 2026-11-28).
격추된 판마다: 드론이 있던 칸 종류(실외/문/창문/실내), 건물에 처음 들어간 뒤 몇 스텝 만인지,
가장 가까운 입구(실외와 붙은 열린 문·창문)까지 거리, 쏜 적의 종류, 쏜 적을 직전에 알고(보거나 기억) 있었는지.
사용: python 실험결과/shot_where_out1.py <모델 폴더> <ppo|dqn> [판 수] [모델 이름(기본 final_model)]"""
import json
import os
import sys
from collections import Counter, deque

sys.path.insert(0, os.getcwd())
import numpy as np
from stable_baselines3 import DQN, PPO

from envs import CQBEnv
from envs.cqb_env import ACTIONS, DOOR_OPEN, OUTSIDE, PASSABLE, WINDOW_OPEN

folder, algo = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
name = sys.argv[4] if len(sys.argv) > 4 else "final_model"
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8"))
model = (PPO if algo == "ppo" else DQN).load(os.path.join(folder, name), device="cpu")
env = CQBEnv(**kw)
rng = np.random.default_rng(0)


def entry_dist(env, pos):
    """pos에서 가장 가까운 입구(실외 칸과 붙은 열린 문·창문)까지 통과 가능 칸으로의 거리."""
    g, h, w = env.grid, env.height, env.width
    entries = {(x, y) for y in range(h) for x in range(w) if g[y, x] in (DOOR_OPEN, WINDOW_OPEN)
               and any(0 <= x + dx < w and 0 <= y + dy < h and g[y + dy, x + dx] == OUTSIDE
                       for dx, dy in ACTIONS.values())}
    q, seen = deque([(pos, 0)]), {pos}
    while q:
        (x, y), d = q.popleft()
        if (x, y) in entries:
            return d
        for dx, dy in ACTIONS.values():
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and (nx, ny) not in seen and g[ny, nx] in PASSABLE:
                seen.add((nx, ny))
                q.append(((nx, ny), d + 1))
    return 99


TILE = {OUTSIDE: "실외", DOOR_OPEN: "문", WINDOW_OPEN: "창문"}
rows = []
for ep in range(n):
    obs, _ = env.reset(seed=10_000 + ep)
    done, inside_at = False, None
    while not done:
        if algo == "dqn" and rng.random() < 0.1:
            a = int(rng.integers(env.action_space.n))
        else:
            a = int(model.predict(obs, deterministic=False)[0])
        known_before = env.known_enemies | env.remembered_enemies
        obs, _, te, tr, info = env.step(a)
        done = te or tr
        x, y = env.agent
        if env.grid[y, x] != OUTSIDE and inside_at is None:
            inside_at = env.steps
    if info["shot_down"]:
        shooters = [i for i, aim in enumerate(env.aiming) if aim]
        rows.append(dict(
            tile=TILE.get(int(env.grid[y, x]), "실내"),
            since_in=(env.steps - inside_at) if inside_at is not None else -1,
            edist=entry_dist(env, (x, y)),
            kinds=[env.enemies[i].kind for i in shooters],
            known=any(i in known_before for i in shooters),
            explore=info["explore_ratio"], goal=env.goal))
k = len(rows)
print(f"[{os.path.basename(folder)} {name}] {n}판 중 격추 {k}판")
if k:
    since = np.array([r["since_in"] for r in rows])
    ed = np.array([r["edist"] for r in rows])
    print("  드론 위치 칸:", dict(Counter(r["tile"] for r in rows)))
    print(f"  건물 들어간 뒤 몇 스텝: 10 이하 {np.mean((since >= 0) & (since <= 10)):.0%} | 11~30 {np.mean((since > 10) & (since <= 30)):.0%}"
          f" | 31 이상 {np.mean(since > 30):.0%} | 중앙값 {np.median(since):.0f}")
    print(f"  입구까지 거리: 0~2칸 {np.mean(ed <= 2):.0%} | 3~5칸 {np.mean((ed > 2) & (ed <= 5)):.0%} | 6칸 이상 {np.mean(ed > 5):.0%}")
    print("  쏜 적 종류:", dict(Counter(kd for r in rows for kd in r["kinds"])))
    print(f"  쏜 적을 직전에 알고 있었음: {np.mean([r['known'] for r in rows]):.0%}")
    print(f"  격추 때 탐색 진행(목표 대비): 평균 {np.mean([r['explore'] / r['goal'] for r in rows]):.0%}")
