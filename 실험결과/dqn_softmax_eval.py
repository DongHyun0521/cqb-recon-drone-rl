"""DQN 행동을 '점수에 비례한 확률'(볼츠만/소프트맥스, p ∝ exp(Q/T))로 고르는 평가 (Claude 작성, 2026-11-28).
재학습 없음: 이미 학습된 Q값에서 행동 고르는 방식만 바꿈. T가 작을수록 최선 행동만 고르는 것에 가까움.
사용: python 실험결과/dqn_softmax_eval.py <모델 폴더> <T 목록 쉼표> [판 수] [모델 이름(기본 final_model)]"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np
import torch as th
from stable_baselines3 import DQN

from envs import CQBEnv

folder, temps = sys.argv[1], [float(t) for t in sys.argv[2].split(",")]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
name = sys.argv[4] if len(sys.argv) > 4 else "final_model"
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8"))
model = DQN.load(os.path.join(folder, name), device="cpu")
env = CQBEnv(**kw)


def qvals(obs):
    with th.no_grad():
        t, _ = model.policy.obs_to_tensor(obs)
        return model.policy.q_net(t)[0].numpy()


for T in temps:
    rng = np.random.default_rng(0)
    succ = shot = 0
    explore, gaps = [], []
    for ep in range(n):
        obs, _ = env.reset(seed=10_000 + ep)
        done = False
        while not done:
            q = qvals(obs)
            s = np.sort(q)
            gaps.append(s[-1] - s[-2])
            z = (q - q.max()) / T
            p = np.exp(z) / np.exp(z).sum()
            a = int(rng.choice(len(q), p=p))
            obs, _, te, tr, info = env.step(a)
            done = te or tr
        succ += info["success"]
        shot += info["shot_down"]
        explore.append(info["explore_ratio"])
    print(f"[{os.path.basename(folder)} {name} 확률 선택 T={T}] {n}판: 성공 {succ / n:.0%} | 격추 {shot / n:.0%} | "
          f"시간초과 {(n - succ - shot) / n:.0%} | 탐색률 {np.mean(explore):.1%} | "
          f"1·2등 Q값 차이 중앙값 {np.median(gaps):.3f}", flush=True)
