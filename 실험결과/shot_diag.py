"""격추 원인 진단: 격추된 순간 어떤 행동이었는지(경계 자동 이동 / 직접 이동), 쏜 적이 어떤 종류였는지,
그 적의 감시 구역을 드론이 알고 있었는지, 직전에 적 옆칸(소음)에 있었는지.
사용: python shot_diag.py <모델 폴더> <ppo|dqn> <stoch|eps0.1> [판 수]"""
import json, os, sys
from collections import Counter
sys.path.insert(0, os.getcwd())
import numpy as np
from stable_baselines3 import DQN, PPO
from envs import CQBEnv
from envs.cqb_env import ACTIONS
folder, algo, mode = sys.argv[1:4]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 100
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8"))
for item in filter(None, os.environ.get("EXTRA", "").split(",")): k, v = item.split("="); kw[k] = int(v)
model = (PPO if algo == "ppo" else DQN).load(os.path.join(folder, os.environ.get("MODEL", "final_model")), device="cpu")
env = CQBEnv(**kw); rng = np.random.default_rng(0)
eps = float(mode[3:]) if mode.startswith("eps") else 0.0
FA = len(ACTIONS)
c = Counter(); shots = 0
for ep in range(n):
    obs, _ = env.reset(seed=10_000 + ep); done = False
    while not done:
        if algo == "ppo":
            a = int(model.predict(obs, deterministic=False)[0])
        else:
            a = int(rng.integers(env.action_space.n)) if rng.random() < eps else int(model.predict(obs, deterministic=True)[0])
        known_before = set(env.known_enemies)
        adj_before = {i for i, e in enumerate(env.enemies) if env._adjacent(e.pos, env.agent)}
        alerted_before = {i for i, e in enumerate(env.enemies) if e.alerted}
        obs, _, te, tr, info = env.step(a); done = te or tr
        if info["shot_down"]:
            shots += 1
            c["행동:" + {getattr(env, "act_frontier", FA): "경계 자동", getattr(env, "act_cautious", None): "조심 이동", getattr(env, "act_wait", None): "대기"}.get(a, "직접")] += 1
            shooters = [i for i, v in enumerate(env.enemy_views) if env.agent in v]
            i = shooters[0] if shooters else None
            if i is None:
                c["쏜 적 불명"] += 1; continue
            c["적 종류:" + env.enemies[i].kind] += 1
            c["감시 구역 " + ("알고 있었음" if i in known_before else "몰랐음")] += 1
            c["소음 " + ("들킴(옆칸/돌아봄)" if (i in adj_before or i in alerted_before) else "아님")] += 1
print(f"{os.path.basename(folder)} 격추 {shots}판 / {n}판")
for k, v in sorted(c.items()):
    print(f"  {k}: {v} ({v / max(shots, 1):.0%})")
