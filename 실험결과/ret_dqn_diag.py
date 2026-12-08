"""귀환 DQN 실패 원인 진단 (Claude 작성, 2026-11-29). 학습 없음.
N판 동안 단계별(탐색 중 / 귀환 중) 행동 비율, Q값 1등 행동 비율, 1·2등 Q값 차이, 실외에 있던 비율,
시간초과 판의 마지막 100스텝(실외 비율, 방문 칸 수, 출발점까지 거리), 건물 진입 여부를 출력.
PPO도 넣을 수 있음(Q값 항목은 생략).
사용: python 실험결과/ret_dqn_diag.py <모델 폴더> <ppo|dqn> [판 수] [stoch|det|soft1|eps10]"""
import json
import os
import sys
from collections import deque

sys.path.insert(0, os.getcwd())
import numpy as np
import torch
from stable_baselines3 import DQN, PPO

from envs import CQBEnv
from envs.cqb_env import OUTSIDE

folder, algo = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 30
mode = sys.argv[4] if len(sys.argv) > 4 else ("stoch" if algo == "ppo" else "soft1")
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8"))
model = (PPO if algo == "ppo" else DQN).load(os.path.join(folder, "final_model"), device="cpu")
env = CQBEnv(**kw)
A = env.action_space.n
names = ["상", "하", "좌", "우", "경계", "출발점"][:A]
rng = np.random.default_rng(0)

cnt = {ph: np.zeros(A) for ph in ("탐색", "귀환")}
top = {ph: np.zeros(A) for ph in ("탐색", "귀환")}
qsum = {ph: np.zeros(A) for ph in ("탐색", "귀환")}
gaps = {ph: [] for ph in ("탐색", "귀환")}
out_steps = {ph: [0, 0] for ph in ("탐색", "귀환")}
to_out, to_cells, to_home, never_in, res = [], [], [], 0, []
for ep in range(n):
    obs, _ = env.reset(seed=10_000 + ep)
    done, entered, last = False, False, deque(maxlen=100)
    while not done:
        ph = "귀환" if env.returning else "탐색"
        q = None
        if algo == "dqn":
            with torch.no_grad():
                q = model.policy.q_net(model.policy.obs_to_tensor(obs)[0])[0].cpu().numpy()
            s = np.sort(q)
            gaps[ph].append(s[-1] - s[-2])
            top[ph][int(q.argmax())] += 1
            qsum[ph] += q
        if mode == "eps10" and rng.random() < 0.1:
            a = int(rng.integers(A))
        elif mode == "soft1" and q is not None:
            p = np.exp(q - q.max())
            a = int(rng.choice(A, p=p / p.sum()))
        else:
            a = int(model.predict(obs, deterministic=(mode == "det"))[0])
        cnt[ph][a] += 1
        obs, _, te, tr, info = env.step(a)
        done = te or tr
        x, y = env.agent
        is_out = env.grid[y, x] == OUTSIDE
        entered |= not is_out
        out_steps[ph][0] += is_out
        out_steps[ph][1] += 1
        last.append((x, y, is_out))
    never_in += not entered
    r = "성공" if info["success"] else ("격추" if info["shot_down"] else "시간초과")
    res.append(r)
    if r == "시간초과":
        to_out.append(np.mean([p[2] for p in last]))
        to_cells.append(len({(p[0], p[1]) for p in last}))
        hd = getattr(env, "home_dist", None)
        to_home.append(hd[env.agent[1], env.agent[0]] if hd is not None else np.nan)

print(f"[{os.path.basename(folder)} {mode} {n}판] 성공 {res.count('성공')} | 격추 {res.count('격추')} | "
      f"시간초과 {res.count('시간초과')} | 건물에 한 번도 안 들어감 {never_in}판")
for ph in ("탐색", "귀환"):
    if cnt[ph].sum() == 0:
        continue
    line = f"   {ph} 중 ({int(cnt[ph].sum())}스텝, 실외 {out_steps[ph][0] / max(out_steps[ph][1], 1):.0%}) 고른 행동: " + \
           " ".join(f"{nm} {c / cnt[ph].sum():.0%}" for nm, c in zip(names, cnt[ph]))
    if algo == "dqn":
        line += "\n      Q값 1등 행동: " + " ".join(f"{nm} {c / top[ph].sum():.0%}" for nm, c in zip(names, top[ph]))
        line += "\n      평균 Q값: " + " ".join(f"{nm} {v / top[ph].sum():.2f}" for nm, v in zip(names, qsum[ph]))
        line += f"\n      1·2등 Q값 차이 중앙값 {np.median(gaps[ph]):.3f}"
    print(line)
if to_out:
    print(f"   시간초과 {len(to_out)}판 마지막 100스텝: 실외 {np.mean(to_out):.0%} | 방문 칸 {np.mean(to_cells):.1f}개 | "
          f"끝났을 때 출발점까지 거리 평균 {np.mean(to_home):.1f}칸", flush=True)
