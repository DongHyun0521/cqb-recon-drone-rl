"""시간초과 진단: 실패 원인이 '아깝게 못 채움'인지 '중간에 멈춰 맴돎'인지 확인.
사용: python diag.py <모델 폴더> <ppo|dqn|random> <stoch|det|eps0.05> <맵 이름|same> [에피소드 수]
출력: 결과 비율, 시간초과 판의 (최종 탐색률 / 성공 기준) 분포, 마지막으로 새 칸을 본 스텝,
      남은 칸까지 거리, 같은 칸 재방문 정도"""
import json
import os
import sys
from collections import deque

sys.path.insert(0, os.getcwd())
import numpy as np  # noqa: E402
from stable_baselines3 import DQN, PPO  # noqa: E402

from envs import CQBEnv  # noqa: E402
from envs.cqb_env import ACTIONS, PASSABLE  # noqa: E402

folder, algo, mode, map_name = sys.argv[1:5]
n = int(sys.argv[5]) if len(sys.argv) > 5 else 100
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8"))
if map_name != "same":
    kw["map_name"] = map_name
env = CQBEnv(**kw)
rng = np.random.default_rng(0)
model = None if algo == "random" else (PPO if algo == "ppo" else DQN).load(os.path.join(folder, os.environ.get("MODEL", "final_model")), device="cpu")
eps = float(mode[3:]) if mode.startswith("eps") else 0.0


def act(obs):
    if model is None or (eps and rng.random() < eps):
        return int(rng.integers(env.action_space.n))
    return int(model.predict(obs, deterministic=(mode != "stoch"))[0])


def dist_to_unrevealed(env):
    """드론 현재 위치에서 아직 안 본 탐색 대상 칸(을 볼 수 있는 칸)까지 이동 거리 (BFS, 적 무시)"""
    target = env.explorable & ~env.revealed
    if not target.any():
        return 0
    start = env.agent
    q, seen = deque([(start, 0)]), {start}
    while q:
        (x, y), d = q.popleft()
        if target[y, x]:
            return d
        for dx, dy in ACTIONS.values():
            nx, ny = x + dx, y + dy
            if 0 <= nx < env.width and 0 <= ny < env.height and (nx, ny) not in seen \
                    and env.grid[ny, nx] in PASSABLE:
                seen.add((nx, ny))
                q.append(((nx, ny), d + 1))
    return -1   # 닿을 수 없음


rows = []
for ep in range(n):
    obs, _ = env.reset(seed=10_000 + ep)
    done, last_new, prev, visits = False, 0, env.explore_ratio, {}
    while not done:
        obs, _, te, tr, info = env.step(act(obs))
        done = te or tr
        visits[env.agent] = visits.get(env.agent, 0) + 1
        if env.explore_ratio > prev + 1e-9:
            last_new, prev = info["steps"], env.explore_ratio
    rows.append(dict(ratio=info["explore_ratio"], goal=env.goal, success=info["success"], shot=info["shot_down"],
                     timeout=tr and not info["success"] and not info["shot_down"], steps=info["steps"],
                     last_new=last_new, dist=dist_to_unrevealed(env), uniq=len(visits),
                     n_enemy=len(env.enemies)))

S = np.mean
succ = [r for r in rows if r["success"]]
to = [r for r in rows if r["timeout"]]
label = f"{os.path.basename(folder)[:22]} {algo} {mode} @{kw['map_name']}"
print(f"\n== {label} ({n}판, 적 수 평균 {S([r['n_enemy'] for r in rows]):.1f}명)")
print(f"  탐색률 {S([r['ratio'] for r in rows]):.1%} | 성공 {len(succ)/n:.0%} | 격추 {S([r['shot'] for r in rows]):.0%} | "
      f"시간초과 {len(to)/n:.0%} | 성공 기준 평균 {S([r['goal'] for r in rows]):.1%}")
if to:
    frac = np.array([r["ratio"] / r["goal"] for r in to])
    print(f"  [시간초과 {len(to)}판] 최종 탐색률/성공기준: ≥95% {np.mean(frac >= .95):.0%} | 85~95% "
          f"{np.mean((frac >= .85) & (frac < .95)):.0%} | 70~85% {np.mean((frac >= .7) & (frac < .85)):.0%} | "
          f"<70% {np.mean(frac < .7):.0%}  (평균 {frac.mean():.0%})")
    ln = np.array([r["last_new"] for r in to])
    print(f"  마지막으로 새 칸을 본 스텝: 평균 {ln.mean():.0f} | 중앙값 {np.median(ln):.0f} | "
          f"400스텝 이전에 멈춤 {np.mean(ln < 400):.0%}  (최대 {to[0]['steps']}스텝)")
    d = np.array([r["dist"] for r in to])
    print(f"  끝났을 때 가장 가까운 안 본 칸까지 거리: 평균 {d[d >= 0].mean():.1f}칸 | 중앙값 {np.median(d[d >= 0]):.0f}칸 | "
          f"닿을 수 없음 {np.mean(d < 0):.0%}")
    print(f"  방문한 서로 다른 칸 수 평균 {S([r['uniq'] for r in to]):.0f}  (800스텝 중)")
if succ:
    print(f"  [성공 {len(succ)}판] 평균 {S([r['steps'] for r in succ]):.0f}스텝")
