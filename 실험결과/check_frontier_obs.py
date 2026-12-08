"""탐색 경계 관측 채널 검증: (1) 모양 (2) 경계 정의 직접 확인 (3) 끄면 기존 관측과 동일 (4) 기존 모델 로드·예측"""
import json, os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
from stable_baselines3 import PPO
from envs import CQBEnv
from envs.cqb_env import ACTIONS, PASSABLE
kw = json.load(open("models/ppo_random20_r2_e0_cnn_ego_r2_s1/env_kwargs.json", encoding="utf-8"))
a = CQBEnv(**kw); b = CQBEnv(**kw, frontier_obs=True)
print("관측 모양: 끔", a.observation_space.shape, "| 켬", b.observation_space.shape)
rng = np.random.default_rng(0); bad = 0; diff = 0; counts = []
for ep in range(5):
    oa, _ = a.reset(seed=500 + ep); ob, _ = b.reset(seed=500 + ep); done = False; t = 0
    while not done:
        diff += int(not np.array_equal(oa, ob[:-1]))
        m = b._frontier_mask(); counts.append(m.sum())
        for y in range(b.height):
            for x in range(b.width):
                want = bool(b.revealed[y, x] and b.grid[y, x] in PASSABLE and any(
                    0 <= x + dx < b.width and 0 <= y + dy < b.height and not b.revealed[y + dy, x + dx]
                    for dx, dy in ACTIONS.values()))
                bad += int(want != m[y, x])
        # 경계 채널이 ego 관측에서도 같은 칸 수인지
        assert ob[-1].astype(bool).sum() == m.sum()
        if ep == 0 and t == 30:
            print("30스텝 시점 (#=벽 . =드러난 통로 F=경계 D=드론 공백=모름)")
            for y in range(b.height):
                row = ""
                for x in range(b.width):
                    if (x, y) == tuple(b.agent): row += "D"
                    elif m[y, x]: row += "F"
                    elif not b.revealed[y, x]: row += " "
                    elif b.grid[y, x] in PASSABLE: row += "."
                    else: row += "#"
                print("   " + row)
        act = int(rng.integers(4))
        oa, _, te, tr, _ = a.step(act); ob, _, te2, tr2, _ = b.step(act); done = te or tr; t += 1
        assert (te, tr) == (te2, tr2)
print(f"경계 정의 불일치 칸: {bad} | 기존 8채널과 다른 스텝: {diff} | 스텝당 경계 칸 평균 {np.mean(counts):.1f}")
m = PPO.load("models/ppo_random20_r2_cnn_ego_r2_s1/final_model", device="cpu")
o, _ = a.reset(seed=1); print("기존 모델(끔) 예측:", int(m.predict(o)[0]))
