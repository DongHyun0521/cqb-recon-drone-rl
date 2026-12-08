"""체크포인트별 탐색률 · 격추 · 건물 진입률 (확률적 PPO / 결정적 DQN)"""
import json, sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
from stable_baselines3 import PPO, DQN
from envs import CQBEnv
from envs.maps import OUTSIDE
folder, algo, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); names = sys.argv[4:]
kw = json.load(open(f"{folder}/env_kwargs.json", encoding="utf-8"))
cls = PPO if algo == "ppo" else DQN
for name in names:
    m = cls.load(f"{folder}/{name}", device="cpu"); env = CQBEnv(**kw); rows = []
    for ep in range(n):
        obs, _ = env.reset(seed=10_000 + ep); done = False; inside = False
        while not done:
            a, _ = m.predict(obs, deterministic=(algo == "dqn"))
            obs, r, te, tr, info = env.step(int(a)); done = te or tr
            x, y = env.agent; inside = inside or env.grid[y, x] != OUTSIDE
        rows.append((info["explore_ratio"], info["shot_down"], inside))
    a = np.array(rows, float)
    print(f"{name:28s} 탐색률 {a[:,0].mean():.1%} | 격추 {a[:,1].mean():.0%} | 건물 진입 {a[:,2].mean():.0%}")
