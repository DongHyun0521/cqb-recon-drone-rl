"""수정 전/후 비교 + A 설정 점검"""
import sys, os, importlib.util
sys.path.insert(0, os.getcwd())
import numpy as np
from envs import CQBEnv
from envs.maps import OUTSIDE
spec = importlib.util.spec_from_file_location("old_env", sys.argv[1])
def roll(env, n=5, seed=0):
    rng = np.random.default_rng(seed); out = []
    for ep in range(n):
        obs, _ = env.reset(seed=500 + ep); tot = 0; done = False; h = [obs.sum()]
        while not done:
            obs, r, te, tr, info = env.step(int(rng.integers(4))); tot += r; done = te or tr; h.append(obs.sum())
        out.append((round(tot, 4), info["explore_ratio"], int(np.sum(h))))
    return out
base = dict(sensor_radius=3, noise_detect=1, block_corners=1, obs_uint8=1, shot_delay=1, target_relative=1, min_safe_explore=0.9, shot_remaining_penalty=1, obs_mode="ego")
import envs.cqb_env as new
# 기존 설정 결과가 그대로인지: 백업본 모듈로 같은 롤아웃
sys.modules.pop("old_env", None)
old = importlib.util.module_from_spec(spec); old.__package__ = "envs"; spec.loader.exec_module(old)
for kw in [dict(map_name="random20_dyn", max_steps=600, target_explore=0.95),
           dict(map_name="random20_ret_e0", max_steps=800, target_explore=0.6, return_home=1, r_home=0.5, return_no_revisit=1)]:
    a = roll(old.CQBEnv(**base, **kw)); b = roll(new.CQBEnv(**base, **kw))
    print(kw["map_name"], "동일" if a == b else f"다름 {a} {b}")
env = CQBEnv(**base, map_name="random20_ret", max_steps=600, target_explore=0.95, start_outside=1)
print("관측", env.observation_space.shape)
outs = 0
for ep in range(30):
    env.reset(seed=900 + ep); x, y = env.start_pos; outs += env.grid[y, x] == OUTSIDE
print("실외 출발", outs, "/30, 적 수 예", len(env.enemies), "목표", round(env.goal, 3))
print("A 무작위", np.mean([r[1] for r in roll(env, 20)]))
