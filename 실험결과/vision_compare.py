"""0단계: 적 시야 3칸 vs 2칸 비교 (기존 파일 수정 없이, 메모리 안에서만 맵 설정을 복사해 시야만 바꿈)
사용: python vision_compare.py [에피소드 수]"""
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
from envs import CQBEnv
from envs.maps import RANDOM_MAPS

n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
BASE = dict(obs_mode="ego", sensor_radius=3, noise_detect=1, block_corners=1, obs_uint8=1, shot_delay=1,
            target_relative=1, target_explore=0.95, min_safe_explore=0.9, shot_remaining_penalty=1,
            noise_aim=int(os.environ.get("NOISE_AIM", "0")))
cases = [("random10_dyn", 400), ("random20_dyn", 800)]
for base_map, max_steps in cases:
    for rng_ in (3, 2):
        name = f"_cmp_{base_map}_r{rng_}"
        RANDOM_MAPS[name] = {**RANDOM_MAPS[base_map], "enemy_range": rng_}   # 메모리 안에서만 추가
        env = CQBEnv(map_name=name, max_steps=max_steps, **BASE)
        rng = np.random.default_rng(0); rows = []
        for ep in range(n):
            obs, _ = env.reset(seed=10_000 + ep)
            cov = len({c for c in env._coverage() if env.explorable[c[1], c[0]]}) / env.n_explorable
            tries, goal, safe = env.generation_tries, env.goal, env.max_safe_explore()
            done = False
            while not done:
                obs, _, te, tr, info = env.step(int(rng.integers(4))); done = te or tr
            rows.append((tries, cov, safe, goal, info["explore_ratio"], info["success"], info["shot_down"], tr))
        a = np.array(rows, float)
        print(f"{base_map} 적 시야 {rng_}칸 | 맵 채택률 {1/a[:,0].mean():5.1%} | 감시될 수 있는 칸 {a[:,1].mean():5.1%} | "
              f"안전 탐색 가능 {a[:,2].mean():5.1%} | 목표 {a[:,3].mean():5.1%} || 무작위: 탐색률 {a[:,4].mean():5.1%} "
              f"성공 {a[:,5].mean():4.1%} 격추 {a[:,6].mean():5.1%} 시간초과 {a[:,7].mean():5.1%}", flush=True)
