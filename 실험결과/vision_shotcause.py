"""20×20 격추 원인 분해: 소음(바로 옆) vs 시야, 격추 시점 (적 시야 3 vs 2)"""
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
from envs import CQBEnv
from envs.maps import RANDOM_MAPS
n = int(sys.argv[1])
BASE = dict(obs_mode="ego", sensor_radius=3, noise_detect=1, block_corners=1, obs_uint8=1, shot_delay=1,
            target_relative=1, target_explore=0.95, min_safe_explore=0.9, shot_remaining_penalty=1, max_steps=800)
for rng_ in (3, 2):
    name = f"_cmp_r{rng_}"; RANDOM_MAPS[name] = {**RANDOM_MAPS["random20_dyn"], "enemy_range": rng_}
    env = CQBEnv(map_name=name, **BASE); rng = np.random.default_rng(0); rows = []
    for ep in range(n):
        env.reset(seed=10_000 + ep); done = False
        while not done:
            alerted_adj = any(e.alerted for e in env.enemies)   # 이번 스텝에 돌아보는 적이 있으면 소음 격추 후보
            _, _, te, tr, info = env.step(int(rng.integers(4))); done = te or tr
        if info["shot_down"]:
            noise = alerted_adj and any(env._adjacent(e.pos, env.agent) for e in env.enemies)
            rows.append((1, noise, info["steps"]))
        else:
            rows.append((0, 0, info["steps"]))
    a = np.array(rows, float); s = a[a[:, 0] == 1]
    print(f"적 시야 {rng_}칸: 격추 {a[:,0].mean():.1%} (그중 소음 {s[:,1].mean():.0%}, 시야 {1-s[:,1].mean():.0%}) | 격추 시점 평균 {s[:,2].mean():.0f}스텝")
