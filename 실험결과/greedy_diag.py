"""DQN이 무작위 행동 0%(최선 행동만)일 때 왜 실패하는지 진단 (Claude 작성, 2026-11-24)
판마다 끝난 이유, 마지막 100스텝 동안 다녀간 서로 다른 칸 수(제자리 맴돌기 정도),
행동별 비율, '움직이지 못한 스텝'(벽 박기·방패에 막힘·경계 행동인데 제자리) 비율을 출력.
사용: python 실험결과/greedy_diag.py <모델 폴더> [판 수] [무작위 비율]   (cqb_drone 폴더에서 실행)"""
import json, os, sys
from collections import Counter
sys.path.insert(0, os.getcwd())
import numpy as np
from stable_baselines3 import DQN
from envs import CQBEnv

folder = sys.argv[1]; n_ep = int(sys.argv[2]) if len(sys.argv) > 2 else 30
eps = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8"))
env = CQBEnv(**kw); m = DQN.load(os.path.join(folder, "final_model"), device="cpu")
rng = np.random.default_rng(0); nA = env.action_space.n
end = Counter(); acts = Counter(); stuck = Counter(); last_cells = []; first_stall = []
for ep in range(n_ep):
    o, _ = env.reset(seed=10_000 + ep); done = False; path = []; last_new = 0; t = 0
    seen = int(env.revealed.sum()) if hasattr(env, "revealed") else None
    while not done:
        a = int(rng.integers(nA)) if rng.random() < eps else int(m.predict(o, deterministic=True)[0])
        before = env.agent
        o, _, te, tr, info = env.step(a); done = te or tr; t += 1
        name = "경계" if a == env.act_frontier else "직접"
        acts[name] += 1
        if env.agent == before:
            stuck[name] += 1
        path.append(env.agent)
        if seen is not None and int(env.revealed.sum()) > seen:
            seen = int(env.revealed.sum()); last_new = t
    end["성공" if info["success"] else "격추" if info["shot_down"] else "시간초과"] += 1
    if not info["success"] and not info["shot_down"]:
        last_cells.append(len(set(path[-100:]))); first_stall.append(last_new)
tot = sum(acts.values())
print(f"{os.path.basename(folder)} 무작위 {eps:.0%}, {n_ep}판: " + ", ".join(f"{k} {v}" for k, v in end.items()))
print("  행동 비율: " + ", ".join(f"{k} {v / tot:.0%}" for k, v in acts.items())
      + " | 제자리에 머문 비율: " + ", ".join(f"{k} 행동의 {stuck[k] / max(acts[k], 1):.0%}" for k in acts))
if last_cells:
    print(f"  시간초과 판: 마지막 100스텝 동안 다녀간 칸 평균 {np.mean(last_cells):.1f}개 (최소 {min(last_cells)}), "
          f"마지막으로 새 칸을 본 스텝 평균 {np.mean(first_stall):.0f}")
