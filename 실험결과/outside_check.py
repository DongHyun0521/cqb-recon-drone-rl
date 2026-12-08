import json, sys, glob, os
import numpy as np
sys.path.insert(0, os.getcwd())
from stable_baselines3 import PPO, DQN
from envs import CQBEnv
from envs.maps import OUTSIDE
RUNNAME = sys.argv[1] if len(sys.argv) > 1 else "random20_ret_e1_cnn_ego_long1_s0"
for algo, cls in (("ppo", PPO), ("dqn", DQN)):
    d = f"models/{algo}_{RUNNAME}"
    kw = json.load(open(f"{d}/env_kwargs.json", encoding="utf-8"))
    ck = sorted(glob.glob(f"{d}/checkpoints/*.zip"), key=lambda p: int(p.split("_")[-2]))[-1]
    model = cls.load(ck, device="cpu")
    env = CQBEnv(**kw)
    out, ent, ex, shot, col = [], [], [], [], []
    for ep in range(20):
        obs, _ = env.reset(seed=5000 + ep)
        n_out = n = 0; entered = False; done = False
        while not done:
            a, _ = model.predict(obs, deterministic=(algo == "dqn"))
            obs, r, term, trunc, info = env.step(int(a))
            done = term or trunc
            x, y = env.agent
            o = env.grid[y, x] == OUTSIDE
            n_out += o; n += 1; entered |= not o
        out.append(n_out / n); ent.append(entered); ex.append(info["explore_ratio"]); shot.append(info["shot_down"]); col.append(info["collisions"])
    print(f"{algo} 충돌 {np.mean(col):.0f}회", f"{algo} {os.path.basename(ck)}: 실외 체류 {np.mean(out):.0%}, 건물 진입한 에피소드 {np.mean(ent):.0%}, 탐색률 {np.mean(ex):.1%}, 격추 {np.mean(shot):.0%}")
