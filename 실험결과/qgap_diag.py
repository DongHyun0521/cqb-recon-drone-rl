"""DQN이 행동을 얼마나 구분하는지 진단 (Claude 작성, 2026-11-24)
학습된 DQN으로 20판(무작위 행동 10%)을 돌며 지나간 모든 상태의 Q값을 모아
Q값 크기, 1위·2위 행동의 Q값 차이, 행동별 평균 Q, 최선 행동 비율을 출력.
비교용으로 같은 환경에서 무작위·경계 자동 이동 규칙의 100판 성적도 출력(--baseline).
사용: python 실험결과/qgap_diag.py <모델 폴더> [--baseline]   (cqb_drone 폴더에서 실행)"""
import json, os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
import torch as th
from stable_baselines3 import DQN
from envs import CQBEnv

folder = sys.argv[1]
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8"))
env = CQBEnv(**kw); n = env.action_space.n; rng = np.random.default_rng(0)
m = DQN.load(os.path.join(folder, "final_model"), device="cpu")
Q = []
for ep in range(20):
    o, _ = env.reset(seed=20_000 + ep); done = False
    while not done:
        with th.no_grad():
            q = m.q_net(m.policy.obs_to_tensor(o)[0]).numpy()[0]
        Q.append(q)
        a = int(rng.integers(n)) if rng.random() < 0.1 else int(q.argmax())
        o, _, te, tr, _ = env.step(a); done = te or tr
Q = np.array(Q); s = np.sort(Q, 1); gap = s[:, -1] - s[:, -2]
print(f"{os.path.basename(folder)}: 상태 {len(Q)}개 | Q 평균 {Q.mean():.2f} (상태 간 표준편차 {Q.max(1).std():.2f})"
      f" | 1위-2위 차이 평균 {gap.mean():.3f}, 중앙값 {np.median(gap):.3f} (Q 크기의 {np.median(gap) / abs(Q.mean()):.1%})")
print("  행동별 평균 Q:", np.round(Q.mean(0), 2), "| 최선 행동 비율:", np.round(np.bincount(Q.argmax(1), minlength=n) / len(Q), 3))

if "--baseline" in sys.argv:
    for name, p in [("균등 무작위", None), ("경계 50%+직접 무작위", 0.5), ("경계 80%+직접 무작위", 0.8), ("항상 경계 자동", 1.0)]:
        S = Sh = T = 0; L = []
        for ep in range(100):
            env.reset(seed=10_000 + ep); done = False; t = 0
            while not done:
                a = int(rng.integers(n)) if p is None else (env.act_frontier if rng.random() < p else int(rng.integers(4)))
                _, _, te, tr, info = env.step(a); done = te or tr; t += 1
            S += info["success"]; Sh += info["shot_down"]; T += (tr and not info["success"])
            if info["success"]:
                L.append(t)
        print(f"  [기준] {name}: 성공 {S}% 격추 {Sh}% 시간초과 {T}% 성공 스텝 {np.mean(L):.0f}")
