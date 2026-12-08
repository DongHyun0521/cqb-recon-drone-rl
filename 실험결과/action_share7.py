"""행동별 비율 (상하좌우 합 / 경계 / 조심 / 대기). 사용: python action_share7.py <모델 폴더> <ppo|dqn> [판 수]"""
import json, os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
from stable_baselines3 import DQN, PPO
from envs import CQBEnv
folder, algo = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 30
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8"))
m = (PPO if algo == "ppo" else DQN).load(os.path.join(folder, "final_model"), device="cpu"); env = CQBEnv(**kw)
names = {env.act_frontier: "경계", env.act_cautious: "조심", env.act_wait: "대기"}
modes = [("확률적", False), ("결정적", True)] if algo == "ppo" else [("최선 행동", True)]
for label, det in modes:
    cnt = np.zeros(env.action_space.n)
    for ep in range(n):
        obs, _ = env.reset(seed=10_000 + ep); done = False
        while not done:
            a = int(m.predict(obs, deterministic=det)[0]); cnt[a] += 1
            obs, _, te, tr, _ = env.step(a); done = te or tr
    p = cnt / cnt.sum()
    print(f"{os.path.basename(folder)} {label}: 직접 {p[:4].sum():.1%} | " + " | ".join(f"{names[i]} {p[i]:.1%}" for i in sorted(k for k in names if k is not None)))
