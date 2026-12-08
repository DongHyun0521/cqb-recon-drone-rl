"""위험 비용 경로(frontier_risk_cost) 검사 (Claude 작성, 2026-12-01).
1) 비용 0으로 다익스트라를 돌리면 기존 최단 경로(BFS)와 첫 걸음이 똑같은지 (경계·출발점 둘 다)
2) 옵션 끔(0)일 때 판 진행이 백업 환경(cqb_env_backup_1201.py)과 똑같은지
3) 비용 5에서 오류 없이 돌고, 경로가 바뀌는 비율
사용: python 실험결과/check_risk_path.py   (cqb_drone 폴더에서 실행)"""
import importlib.util
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np

from envs import CQBEnv

kw = json.load(open("models/ppo_random20_ret_r2_cnn_ego_fashmh_s0/env_kwargs.json", encoding="utf-8"))

# 1) 비용 0 다익스트라 = BFS
env = CQBEnv(**kw)
rng = np.random.default_rng(0)
same = total = 0
for ep in range(20):
    env.reset(seed=10_000 + ep)
    done = False
    while not done:
        bfs_f = env._frontier_step()
        dj_f = env._risk_path_step(env._unsafe_cells()) if env.frontier_risk_cost == 0 else None
        env.frontier_risk_cost = 0
        bfs_h = env._home_step()
        dj_h = env._risk_path_step(env._unsafe_cells(), goal=env.start_pos) if env.agent != env.start_pos else (0, 0)
        total += 2
        same += (bfs_f == dj_f) + (bfs_h == dj_h)
        a = env.act_home if env.returning else (env.act_frontier if rng.random() < 0.8 else int(rng.integers(4)))
        _, _, te, tr, _ = env.step(a)
        done = te or tr
print(f"1) 비용 0 다익스트라 = 기존 BFS: {same}/{total} 일치")

# 2) 옵션 끔 = 백업 환경
spec = importlib.util.spec_from_file_location("envs.cqb_env_old", "실험결과/cqb_env_backup_1201.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
diff = steps = 0
for ep in range(20):
    a_env, b_env = CQBEnv(**kw), old.CQBEnv(**kw)
    oa, _ = a_env.reset(seed=10_000 + ep)
    ob, _ = b_env.reset(seed=10_000 + ep)
    r = np.random.default_rng(ep)
    done = False
    while not done:
        act = int(r.integers(a_env.action_space.n))
        oa, ra, ta, sa, _ = a_env.step(act)
        ob, rb, tb, sb, _ = b_env.step(act)
        steps += 1
        diff += (not np.array_equal(oa, ob)) or ra != rb or ta != tb or sa != sb
        done = ta or sa
print(f"2) 옵션 끔 = 백업 환경: {steps}스텝 중 다름 {diff}")

# 3) 비용 5
env = CQBEnv(**{**kw, "frontier_risk_cost": 5})
changed = calls = 0
for ep in range(20):
    env.reset(seed=10_000 + ep)
    done = False
    while not done:
        if not env.returning:
            new = env._frontier_step()
            env.frontier_risk_cost = 0
            base = env._frontier_step()
            env.frontier_risk_cost = 5
            calls += 1
            changed += new != base
        _, _, te, tr, info = env.step(env.act_home if env.returning else env.act_frontier)
        done = te or tr
print(f"3) 비용 5: 오류 없음, 탐색 중 경계 첫 걸음이 바뀐 비율 {changed}/{calls} ({changed / max(calls, 1):.1%})")

# 4) (2026-12-01) 잠깐 기다리기: risk_wait=0이면 비용 5만 켠 것과 판 진행이 똑같은지, risk_wait=5에서 오류 없이 돌고 얼마나 기다리는지
diff = steps = 0
for ep in range(20):
    a_env = CQBEnv(**{**kw, "frontier_risk_cost": 5})
    b_env = CQBEnv(**{**kw, "frontier_risk_cost": 5, "risk_wait": 0})
    oa, _ = a_env.reset(seed=10_000 + ep)
    ob, _ = b_env.reset(seed=10_000 + ep)
    r = np.random.default_rng(ep)
    done = False
    while not done:
        act = int(r.choice([a_env.act_frontier] * 3 + list(range(a_env.action_space.n))))
        oa, ra, ta, sa, _ = a_env.step(act)
        ob, rb, tb, sb, _ = b_env.step(act)
        steps += 1
        diff += (not np.array_equal(oa, ob)) or ra != rb or ta != tb or sa != sb
        done = ta or sa
print(f"4) 기다리기 0 = 비용 5만: {steps}스텝 중 다름 {diff}")
env = CQBEnv(**{**kw, "frontier_risk_cost": 5, "risk_wait": 5})
waits = total = maxrun = 0
for ep in range(20):
    env.reset(seed=10_000 + ep)
    done, run = False, 0
    while not done:
        before = env.risk_wait_steps
        _, _, te, tr, info = env.step(env.act_home if env.returning else env.act_frontier)
        run = run + 1 if env.risk_wait_steps > before else 0
        maxrun = max(maxrun, run)
        total += 1
        done = te or tr
    waits += env.risk_wait_steps
print(f"   기다리기 5: 오류 없음, 기다린 스텝 {waits}/{total} ({waits / max(total, 1):.1%}), 가장 길게 연달아 기다림 {maxrun}스텝(5 이하여야 함)")
