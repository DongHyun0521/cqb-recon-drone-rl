"""행동 비율: 경계 자동 이동(마지막 행동)을 얼마나 고르는지. 사용: python action_share.py <모델 폴더> [판 수]"""
import json, os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
from stable_baselines3 import PPO
from envs import CQBEnv
folder = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8"))
m = PPO.load(os.path.join(folder, "final_model"), device="cpu"); env = CQBEnv(**kw); A = env.action_space.n
for det in (False, True):
    cnt = np.zeros(A); same_det = 0; tot = 0
    for ep in range(n):
        obs, _ = env.reset(seed=10_000 + ep); done = False
        while not done:
            a = int(m.predict(obs, deterministic=det)[0]); cnt[a] += 1
            obs, _, te, tr, _ = env.step(a); done = te or tr
    print(f"{os.path.basename(folder)} {'결정적' if det else '확률적'}: 경계 자동 {cnt[-1]/cnt.sum():.1%} | 직접 이동 {cnt[:-1].sum()/cnt.sum():.1%} ({int(cnt.sum())}스텝)")
