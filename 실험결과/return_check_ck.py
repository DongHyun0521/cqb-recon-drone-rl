"""귀환 단계에 들어간 판에서 무슨 일이 있었는지: 진입 스텝, 남은 스텝, 출발점까지 거리, 이후 거리 변화."""
import json, sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
from stable_baselines3 import PPO
from envs import CQBEnv
folder, n = sys.argv[1], int(sys.argv[2])
kw = json.load(open(f"{folder}/env_kwargs.json", encoding="utf-8"))
model = PPO.load(f"models/ppo_random20_ret_e0_cnn_ego_c0g60_s0/checkpoints/ckpt_400000_steps", device="cpu")
env = CQBEnv(**kw)
done_steps = []
for ep in range(n):
    obs, _ = env.reset(seed=20_000 + ep); done = False; t0 = None; dists = []; rew_after = 0.0
    while not done:
        a, _ = model.predict(obs, deterministic=False)
        obs, r, te, tr, info = env.step(int(a)); done = te or tr
        if env.returning:
            if t0 is None:
                t0 = env.steps; d0 = env.home_dist[env.agent[1], env.agent[0]]
            else:
                rew_after += r
            dists.append(int(env.home_dist[env.agent[1], env.agent[0]]))
    if t0 is not None:
        print(f"판 {ep}: 귀환 시작 {t0}스텝(남은 {env.max_steps - t0}) | 시작 거리 {d0} | 최소 거리 {min(dists)} | 마지막 거리 {dists[-1]} | 귀환 중 보상 {rew_after:+.1f} | 성공 {info['success']}")
        done_steps.append(t0)
print(f"{n}판 중 {len(done_steps)}판 귀환 단계 진입")
