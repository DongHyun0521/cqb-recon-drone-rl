"""PPO 결정적(가장 확률 높은 행동만) 평가. 사용: python det_eval.py <모델 폴더> [판 수]"""
import json, os, sys
sys.path.insert(0, os.getcwd())
from stable_baselines3 import PPO
from envs import CQBEnv
folder = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8"))
m = PPO.load(os.path.join(folder, "final_model"), device="cpu"); env = CQBEnv(**kw)
s = sh = 0
for ep in range(n):
    obs, _ = env.reset(seed=10_000 + ep); done = False
    while not done:
        obs, _, te, tr, info = env.step(int(m.predict(obs, deterministic=True)[0])); done = te or tr
    s += info["success"]; sh += info["shot_down"]
print(f"{os.path.basename(folder)} 결정적: 성공 {s/n:.0%} | 격추 {sh/n:.0%} | 시간초과 {(n-s-sh)/n:.0%}")
