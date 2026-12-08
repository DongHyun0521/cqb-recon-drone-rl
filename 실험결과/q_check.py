"""DQN 체크포인트별 Q값 크기 (무작위 행동으로 모은 상태에서 max Q 평균/최대)"""
import json, sys, os
sys.path.insert(0, os.getcwd())
import numpy as np, torch
from stable_baselines3 import DQN
from envs import CQBEnv
folder = sys.argv[1]; names = sys.argv[2:]
kw = json.load(open(f"{folder}/env_kwargs.json", encoding="utf-8"))
env = CQBEnv(**kw); rng = np.random.default_rng(0); obs_list = []
for ep in range(5):
    o, _ = env.reset(seed=20_000 + ep); done = False
    while not done:
        obs_list.append(o); o, _, te, tr, _ = env.step(int(rng.integers(4))); done = te or tr
X = np.stack(obs_list[::5])
for name in names:
    m = DQN.load(f"{folder}/{name}", device="cpu")
    with torch.no_grad():
        q = m.q_net(m.q_net.obs_to_tensor(X)[0]).numpy()
    print(f"{name:32s} maxQ 평균 {q.max(1).mean():8.1f} | 최대 {q.max():8.1f} | 최소 {q.min():8.1f}")
