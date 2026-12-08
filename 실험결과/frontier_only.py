"""고전 경계 탐색만 (항상 '경계로 한 걸음', 경계 없으면 무작위 이동) — 방패 켜고/끄고 비교. 사용: python frontier_only.py <모델 폴더(설정용)> [판 수]"""
import json, os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
from envs import CQBEnv
from envs.cqb_env import ACTIONS
folder = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8")); kw["frontier_action"] = 1
for item in filter(None, os.environ.get("EXTRA", "").split(",")): k, v = item.split("="); kw[k] = int(v)
env = CQBEnv(**kw); rng = np.random.default_rng(0); succ = shot = 0; steps = []
for ep in range(n):
    env.reset(seed=10_000 + ep); done = False
    while not done:
        a = len(ACTIONS) if env._frontier_step() != (0, 0) else int(rng.integers(len(ACTIONS)))
        _, _, te, tr, info = env.step(a); done = te or tr
    succ += info["success"]; shot += info["shot_down"]; steps += [env.steps] if info["success"] else []
print(f"경계 탐색만 {os.environ.get('EXTRA','방패 없음')}: 성공 {succ/n:.0%} | 격추 {shot/n:.0%} | 성공 평균 {np.mean(steps):.0f}스텝")
