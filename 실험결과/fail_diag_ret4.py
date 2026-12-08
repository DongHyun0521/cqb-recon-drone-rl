"""위험 비용 경로 재학습 PPO(fashmhr5) 실패 진단 (Claude 작성, 2026-12-01). 평가와 같은 방식(stochm, 시드 10000+판).
격추된 판: 단계(탐색/귀환), 들킨 스텝·격추 스텝의 행동(경계/출발점/직접), 쏜 적 종류, 소음 여부, 직전에 알던 적인지,
   들킨 칸이 이동 전 '예측 위험 칸'이었는지(=위험 비용을 알고도 지나감), 그 스텝에 예측 위험 밖으로 갈 다른 칸이 있었는지
시간초과 판: 단계, 마지막 탐색률/목표, 마지막 200스텝 중 제자리 비율, 경계 경로가 막혀 제자리였던 비율, 서로 다른 칸 수
사용: python 실험결과/fail_diag_ret4.py <모델 폴더> [판 수]"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.getcwd())
import numpy as np
import torch
from stable_baselines3 import PPO

from envs import CQBEnv
from envs.cqb_env import ACTIONS

folder = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8"))
model = PPO.load(os.path.join(folder, "final_model"), device="cpu")
env = CQBEnv(**kw)
rng = np.random.default_rng(0)
A = env.action_space.n


def act(obs):
    with torch.no_grad():
        p = model.policy.get_distribution(model.policy.obs_to_tensor(obs)[0]).distribution.probs[0].cpu().numpy()
    if not env.returning:
        p[env.act_home] = 0.0
    return int(rng.choice(A, p=p / p.sum()))


def aname(a):
    return {env.act_frontier: "경계", env.act_home: "출발점"}.get(a, "직접")


shot, tout = Counter(), Counter()
n_shot = n_to = 0
to_rows = []
for ep in range(n):
    obs, _ = env.reset(seed=10_000 + ep)
    done = False
    hist = []  # 스텝마다 (행동, 이동 전 예측 위험 칸에 들어갔나, 다른 안전 칸 있었나, 위치, 들켰나, 경계 막힘)
    while not done:
        a = act(obs)
        before = env.agent
        risky = env._unsafe_cells(predict=True)
        alt_safe = any(env._move_result(*m) not in risky for m in [(0, 0)] + list(ACTIONS.values()))
        fblocked = (a == env.act_frontier and env._frontier_step() == (0, 0))
        known_before = env.known_enemies | env.remembered_enemies
        adj_before = {i for i, e in enumerate(env.enemies) if env._adjacent(e.pos, env.agent)}
        alerted_before = {i for i, e in enumerate(env.enemies) if e.alerted}
        phase = "귀환" if env.returning else "탐색"
        obs, _, te, tr, info = env.step(a)
        done = te or tr
        spotted = any(env.agent in v for v in env.enemy_views)
        hist.append(dict(a=a, into_risky=env.agent in risky and env.agent != before, alt_safe=alt_safe,
                         pos=env.agent, moved=env.agent != before, spotted=spotted, fblocked=fblocked,
                         known=known_before, adj=adj_before, alerted=alerted_before, phase=phase))
    if info["shot_down"]:
        n_shot += 1
        last = hist[-1]
        prev = hist[-2] if len(hist) > 1 else last
        shot["단계:" + last["phase"]] += 1
        shot["격추 스텝 행동:" + aname(last["a"])] += 1
        shot["들킨 스텝 행동:" + aname(prev["a"])] += 1
        shooters = [i for i, v in enumerate(env.enemy_views) if env.agent in v]
        if shooters:
            i = shooters[0]
            shot["적 종류:" + env.enemies[i].kind] += 1
            shot["직전에 알던 적" if i in prev["known"] else "모르던 적"] += 1
            shot["소음으로 들킴" if (i in prev["adj"] or i in prev["alerted"]) else "시야로 들킴"] += 1
        shot["들킨 칸 = 이동 전 예측 위험 칸 (알고 지나감)" if prev["into_risky"] else "들킨 칸은 예측 밖 / 제자리"] += 1
        if prev["into_risky"]:
            shot["  └ 그때 예측 위험 밖 다른 칸 있었음" if prev["alt_safe"] else "  └ 다른 안전한 칸 없었음"] += 1
    elif not info["success"]:
        n_to += 1
        tail = hist[-200:]
        tout["단계:" + hist[-1]["phase"]] += 1
        to_rows.append(dict(
            explore=info["explore_ratio"] / env.goal if env.goal else 0,
            stay=np.mean([not h["moved"] for h in tail]),
            fblock=np.mean([h["fblocked"] for h in tail]),
            uniq=len({h["pos"] for h in tail}),
            front=np.mean([h["a"] == env.act_frontier for h in tail])))
print(f"[{os.path.basename(folder)} final_model stochm {n}판] 격추 {n_shot}판, 시간초과 {n_to}판")
print(" 격추:")
for k, v in sorted(shot.items()):
    print(f"   {k}: {v}")
if to_rows:
    print(" 시간초과:", dict(tout))
    for key, lab in [("explore", "탐색 진행(목표 대비)"), ("stay", "마지막 200스텝 중 제자리 비율"),
                     ("fblock", "마지막 200스텝 중 '경계 경로 막혀 제자리' 비율"), ("front", "마지막 200스텝 중 경계 행동 비율"),
                     ("uniq", "마지막 200스텝 동안 다녀간 서로 다른 칸 수")]:
        vals = [r[key] for r in to_rows]
        print(f"   {lab}: " + ", ".join(f"{v:.0%}" if key != "uniq" else str(v) for v in vals))
