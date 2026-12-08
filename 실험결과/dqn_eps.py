"""DQN을 ε-greedy(ε=0.05)로 평가 + 같은 칸 반복 방문 정도"""
import json, sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
from stable_baselines3 import DQN
from envs import CQBEnv
folder = sys.argv[1]; eps = float(sys.argv[2]); n = int(sys.argv[3])
kw = json.load(open(f"{folder}/env_kwargs.json", encoding="utf-8"))
m = DQN.load(f"{folder}/final_model", device="cpu"); env = CQBEnv(**kw); rng = np.random.default_rng(0); rows = []
for ep in range(n):
    obs, _ = env.reset(seed=10_000 + ep); done = False; cells = set()
    while not done:
        a = int(rng.integers(env.action_space.n)) if rng.random() < eps else int(m.predict(obs, deterministic=True)[0])
        obs, r, te, tr, info = env.step(a); done = te or tr; cells.add(tuple(env.agent))
    rows.append((info["explore_ratio"], info["success"], len(cells), info["shot_down"]))
a = np.array(rows, float)
print(f"eps={eps}: 탐색률 {a[:,0].mean():.1%} | 성공 {a[:,1].mean():.0%} | 격추 {a[:,3].mean():.0%} | 방문 칸 수 {a[:,2].mean():.0f}")
