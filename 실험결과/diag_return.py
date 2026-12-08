"""귀환 단계에서 정책이 '집에 가까워지는 행동'에 주는 확률, 실제 보상 확인"""
import json, sys, os
sys.path.insert(0, os.getcwd())
import numpy as np, torch
from stable_baselines3 import PPO
from envs import CQBEnv
from envs.cqb_env import ACTIONS, PASSABLE
folder = sys.argv[1]
kw = json.load(open(f"{folder}/env_kwargs.json", encoding="utf-8"))
model = PPO.load(f"{folder}/final_model", device="cpu")
env = CQBEnv(**kw)
acts = list(ACTIONS.values())
p_good = {False: [], True: []}; rews = []
for ep in range(10):
    obs, _ = env.reset(seed=30_000 + ep); done = False
    while not done:
        x, y = env.agent
        d0 = env.home_dist[y, x]
        good = [i for i, (dx, dy) in enumerate(acts) if 0 <= x+dx < env.width and 0 <= y+dy < env.height and env.home_dist[y+dy, x+dx] < d0]
        with torch.no_grad():
            dist = model.policy.get_distribution(model.policy.obs_to_tensor(obs)[0])
            p = dist.distribution.probs[0].numpy()
        p_good[env.returning].append(p[good].sum() if good else np.nan)
        was_ret = env.returning
        a, _ = model.predict(obs, deterministic=False)
        obs, r, te, tr, info = env.step(int(a)); done = te or tr
        if was_ret: rews.append(r)
print("집 쪽 행동 확률 평균 — 탐색 단계 %.3f | 귀환 단계 %.3f" % (np.nanmean(p_good[False]), np.nanmean(p_good[True])))
print("귀환 단계 보상 분포:", {v: rews.count(v) for v in sorted(set(np.round(rews, 3)))})
# 최단경로 정책으로 보상 확인
obs, _ = env.reset(seed=30_000); 
while not env.returning:
    obs, r, te, tr, info = env.step(int(np.random.randint(4)))
    if te or tr: break
x, y = env.agent; d0 = env.home_dist[y, x]
best = min(range(4), key=lambda i: env.home_dist[y+acts[i][1], x+acts[i][0]] if 0<=x+acts[i][0]<env.width and 0<=y+acts[i][1]<env.height else 1e9)
obs, r, *_ = env.step(best); print("최단경로 한 걸음 보상", round(r, 3), "거리", d0, "→", env.home_dist[env.agent[1], env.agent[0]])
