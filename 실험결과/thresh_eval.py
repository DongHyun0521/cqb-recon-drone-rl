"""성공 기준을 바꿔 가며 같은 판에서 성공률 계산 (학습 없음).
성공 기준 t = '안전하게 볼 수 있는 칸'의 t 비율 (환경 기본은 0.95). 정책은 기준을 관측하지 못하므로
기준을 낮춘 환경에서의 움직임은 기준에 닿기 전까지 지금과 완전히 같다 → 처음 닿은 스텝을 기록하면 됨.
사용: python thresh_eval.py <모델 폴더> <ppo|dqn> <stoch|eps0.1> [판 수]"""
import json, os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
from stable_baselines3 import DQN, PPO
from envs import CQBEnv
folder, algo, mode = sys.argv[1:4]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 100
TS = (0.80, 0.85, 0.90, 0.95)
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8"))
for item in filter(None, os.environ.get("EXTRA", "").split(",")): k, v = item.split("="); kw[k] = int(v)
model = (PPO if algo == "ppo" else DQN).load(os.path.join(folder, os.environ.get("MODEL", "final_model")), device="cpu")
env = CQBEnv(**kw); rng = np.random.default_rng(0)
eps = float(mode[3:]) if mode.startswith("eps") else 0.0
first = {t: [] for t in TS}; check95 = 0
for ep in range(n):
    obs, _ = env.reset(seed=10_000 + ep); done = False
    safe = env.goal / env.target_explore          # 안전하게 볼 수 있는 칸 비율
    hit = {t: None for t in TS}
    while not done:
        if algo == "ppo":
            a = int(model.predict(obs, deterministic=False)[0])
        else:
            a = int(rng.integers(env.action_space.n)) if rng.random() < eps else int(model.predict(obs, deterministic=True)[0])
        obs, _, te, tr, info = env.step(a); done = te or tr
        if not info["shot_down"]:
            for t in TS:
                if hit[t] is None and env.explore_ratio >= t * safe - 1e-9:
                    hit[t] = env.steps
    check95 += int(info["success"]) == int(hit[0.95] is not None)
    for t in TS:
        first[t].append(hit[t])
name = os.path.basename(folder.rstrip("/"))
parts = []
for t in TS:
    s = [x for x in first[t] if x is not None]
    parts.append(f"{int(t*100)}%: 성공 {len(s)/n:.0%} ({np.mean(s) if s else float('nan'):.0f}스텝)")
print(f"{algo} {mode:6s} {name[-2:]} | " + " | ".join(parts) + f" | 95% 환경 판정 일치 {check95}/{n}", flush=True)
