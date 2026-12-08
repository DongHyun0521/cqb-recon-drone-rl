"""모델 폴더의 env_kwargs.json으로 평가 (무작위 정책 기준선 포함). 귀환 임무면 귀환 단계 도달률도 출력.
사용: python eval_run.py <모델 폴더> <ppo|dqn> [에피소드 수]"""
import json
import os
import sys

sys.path.insert(0, ".")
import numpy as np  # noqa: E402
from stable_baselines3 import DQN, PPO  # noqa: E402

from envs import CQBEnv  # noqa: E402

folder, algo = sys.argv[1], sys.argv[2]
episodes = int(sys.argv[3]) if len(sys.argv) > 3 else 200
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8"))


def run(policy, label):
    env = CQBEnv(**kw)
    rows = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=10_000 + ep)
        done = False
        while not done:
            obs, _, te, tr, info = env.step(policy(obs))
            done = te or tr
        rows.append((info["explore_ratio"], info.get("returning", False) or info["success"], info["success"],
                     info["shot_down"], tr, info["steps"]))
    a = np.array(rows, float)
    steps = a[a[:, 2] == 1, 5]
    ret = f" | 귀환 단계 도달 {a[:, 1].mean():.1%}" if kw.get("return_home") else ""
    print(f"{label:16s} 탐색률 {a[:, 0].mean():.1%}{ret} | 성공 {a[:, 2].mean():.1%} | 격추 {a[:, 3].mean():.1%} | "
          f"시간초과 {a[:, 4].mean():.1%} | 완료시간 {steps.mean() if len(steps) else float('nan'):.0f}스텝")


rng = np.random.default_rng(0)
run(lambda o: int(rng.integers(4)), "무작위 정책")
cls = PPO if algo == "ppo" else DQN
for name in (("final_model",) if algo == "ppo" else ("best_model", "final_model")):
    m = cls.load(os.path.join(folder, name), device="cpu")
    modes = (False, True) if algo == "ppo" else (True,)
    for det in modes:
        run(lambda o, m=m, det=det: int(m.predict(o, deterministic=det)[0]),
            f"{algo.upper()} {name[:4]} {'결정적' if det else '확률적'}")
