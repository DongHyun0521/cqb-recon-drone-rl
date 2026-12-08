"""확장 1번(창문 + 실외 출발) 학습 중간 점검 (Claude 작성, 2026-11-28).
체크포인트 하나를 env_kwargs.json 설정으로 N판 돌려 성공/격추/시간초과, 건물 진입, 실외 스텝 비율,
시간초과 판의 마지막 100스텝 위치(실내/실외, 방문 칸 수)를 출력. 학습 파일은 건드리지 않음.
사용: python 실험결과/out1_ckpt_diag.py <모델 폴더> <ppo|dqn> <체크포인트 경로(폴더 기준)> [판 수] [stoch|det|eps10]"""
import json
import os
import sys
from collections import deque

sys.path.insert(0, os.getcwd())
import numpy as np
from stable_baselines3 import DQN, PPO

from envs import CQBEnv
from envs.cqb_env import OUTSIDE

folder, algo, ck = sys.argv[1], sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 30
mode = sys.argv[5] if len(sys.argv) > 5 else ("stoch" if algo == "ppo" else "eps10")
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8"))
model = (PPO if algo == "ppo" else DQN).load(os.path.join(folder, ck), device="cpu")
env = CQBEnv(**kw)
rng = np.random.default_rng(0)
succ = shot = 0
entered, first_in, out_share, explore = [], [], [], []
to_last_out, to_last_cells, to_explore = [], [], []
for ep in range(n):
    obs, _ = env.reset(seed=10_000 + ep)
    done, inside_at, out_steps, last = False, None, 0, deque(maxlen=100)
    while not done:
        if mode == "eps10" and rng.random() < 0.1:
            a = int(rng.integers(env.action_space.n))
        else:
            a = int(model.predict(obs, deterministic=(mode != "stoch"))[0])
        obs, _, te, tr, info = env.step(a)
        done = te or tr
        x, y = env.agent
        is_out = env.grid[y, x] == OUTSIDE
        out_steps += is_out
        if not is_out and inside_at is None:
            inside_at = env.steps
        last.append((x, y, is_out))
    succ += info["success"]
    shot += info["shot_down"]
    entered.append(inside_at is not None)
    if inside_at is not None:
        first_in.append(inside_at)
    out_share.append(out_steps / env.steps)
    explore.append(info["explore_ratio"])
    if not info["success"] and not info["shot_down"]:
        to_last_out.append(np.mean([p[2] for p in last]))
        to_last_cells.append(len({(p[0], p[1]) for p in last}))
        to_explore.append(info["explore_ratio"])
to = n - succ - shot
print(f"[{os.path.basename(folder)} {ck} {mode} {n}판] 성공 {succ / n:.0%} | 격추 {shot / n:.0%} | 시간초과 {to / n:.0%} | "
      f"탐색률 {np.mean(explore):.1%} | 건물 진입 {np.mean(entered):.0%} "
      f"(처음 들어간 스텝 평균 {np.mean(first_in) if first_in else float('nan'):.0f}) | 실외 스텝 비율 {np.mean(out_share):.0%}")
if to:
    print(f"   시간초과 {to}판: 탐색률 {np.mean(to_explore):.1%} | 마지막 100스텝 중 실외 {np.mean(to_last_out):.0%} | "
          f"마지막 100스텝 방문 칸 {np.mean(to_last_cells):.1f}개")
