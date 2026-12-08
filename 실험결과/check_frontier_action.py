"""(1) 새 옵션을 끄면 수정 전 환경(백업)과 관측·보상·종료가 완전히 같은지 (2) '경계로 한 걸음'만 쓰는 고전 탐색 정책 성능
(3) 그 정책이 충돌 없이 움직이는지"""
import importlib.util, json, os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
from envs import CQBEnv
spec = importlib.util.spec_from_file_location("envs._old", sys.argv[1]); old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
kw = json.load(open("models/ppo_random20_r2_cnn_ego_r2_s1/env_kwargs.json", encoding="utf-8"))
rng = np.random.default_rng(0); diff = 0; steps = 0
for ep in range(5):
    a, b = CQBEnv(**kw), old.CQBEnv(**kw)
    oa, _ = a.reset(seed=700 + ep); ob, _ = b.reset(seed=700 + ep); diff += int(not np.array_equal(oa, ob)); done = False
    while not done:
        act = int(rng.integers(4))
        oa, ra, ta, tra, _ = a.step(act); ob, rb, tb, trb, _ = b.step(act); steps += 1
        diff += int(not (np.array_equal(oa, ob) and ra == rb and ta == tb and tra == trb)); done = ta or tra
print(f"옵션 끔 vs 수정 전: 다른 스텝 {diff} / {steps}")
for name, extra in (("적 0명", dict(map_name="random20_r2_e0")), ("적 2~4명", {})):
    env = CQBEnv(**{**kw, **extra}, frontier_action=True); rows = []
    for ep in range(100):
        env.reset(seed=10_000 + ep); done = False; safe = env.goal / env.target_explore; hit = {}
        while not done:
            _, _, te, tr, info = env.step(4); done = te or tr
            for t in (0.8, 0.85, 0.9, 0.95):
                if t not in hit and not info["shot_down"] and env.explore_ratio >= t * safe - 1e-9: hit[t] = env.steps
        rows.append((info["explore_ratio"], info["success"], info["shot_down"], info["collisions"], env.steps,
                     *[t in hit for t in (0.8, 0.85, 0.9, 0.95)]))
    r = np.array(rows, float)
    print(f"[경계로 한 걸음만 쓰는 고전 정책, {name}, 100판] 탐색률 {r[:,0].mean():.1%} | 성공 {r[:,1].mean():.0%} | "
          f"격추 {r[:,2].mean():.0%} | 충돌 평균 {r[:,3].mean():.2f} | 기준 80/85/90/95% 성공 "
          f"{r[:,5].mean():.0%}/{r[:,6].mean():.0%}/{r[:,7].mean():.0%}/{r[:,8].mean():.0%} | 성공 판 평균 "
          f"{r[r[:,1]==1,4].mean() if r[:,1].any() else float('nan'):.0f}스텝")
