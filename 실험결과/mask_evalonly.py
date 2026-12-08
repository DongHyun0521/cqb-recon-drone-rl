"""학습 없이 평가 때만 벽 행동 가리기를 적용 (Claude 작성, 2026-11-24): 기존 2번 DQN 모델의 최선 행동에서 막힌 이동만 빼고 고름.
사용: python 실험결과/mask_evalonly.py <모델 폴더> <무작위 비율> [판 수]"""
import json, os, sys
sys.path.insert(0, os.getcwd())
import numpy as np, torch as th
from stable_baselines3 import DQN
from envs import CQBEnv
from dqn_extras import blocked_actions
f, eps = sys.argv[1], float(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
kw = json.load(open(os.path.join(f, "env_kwargs.json"), encoding="utf-8")); env = CQBEnv(**kw)
m = DQN.load(os.path.join(f, "final_model"), device="cpu"); rng = np.random.default_rng(0)
S = Sh = T = 0; L = []
for ep in range(n):
    o, _ = env.reset(seed=10_000 + ep); done = False; t = 0
    while not done:
        if rng.random() < eps:
            a = int(rng.integers(env.action_space.n))
        else:
            with th.no_grad():
                q = m.q_net(m.policy.obs_to_tensor(o)[0])
            a = int(q.masked_fill(blocked_actions(o[None], q.shape[1]), -th.inf).argmax())
        o, _, te, tr, info = env.step(a); done = te or tr; t += 1
    S += info["success"]; Sh += info["shot_down"]; T += not (info["success"] or info["shot_down"])
    if info["success"]: L.append(t)
print(f"{os.path.basename(f)} 평가 때만 가리기, 무작위 {eps:.0%}, {n}판: 성공 {S}% 격추 {Sh}% 시간초과 {T}% 성공 스텝 {np.mean(L) if L else 0:.0f}")
