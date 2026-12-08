"""'출발점으로 한 걸음'(home_action) 추가 확인 (Claude 작성, 2026-11-28).
1) 끈 상태: 백업(cqb_env_backup_1128.py)과 새 코드가 같은 행동에 관측·보상·종료가 매 스텝 완전히 같은지 (설정 4개 × 30판)
2) 켠 상태: 귀환 단계에서 이 행동만 반복하면 출발점에 도착하는지 (적 0명 맵, 탐색은 경계 자동 이동으로)"""
import importlib.util
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np

import envs.cqb_env as new_mod

spec = importlib.util.spec_from_file_location("old_env", "실험결과/cqb_env_backup_1128.py")
old_mod = importlib.util.module_from_spec(spec)
sys.modules["old_env"] = old_mod
spec.loader.exec_module(old_mod)

base = dict(obs_mode="ego", sensor_radius=3, noise_detect=1, block_corners=1, obs_uint8=1, shot_delay=1, noise_aim=1,
            max_steps=800, target_relative=1, target_explore=0.95, min_safe_explore=0.9, shot_remaining_penalty=1,
            frontier_action=1, safety_shield=1, enemy_memory=20)
configs = [dict(map_name="random20_r2"), dict(map_name="random20_r2", cautious_action=1, wait_action=1),
           dict(map_name="random20_ret_r2", start_outside=1),
           dict(map_name="random20_ret_r2", return_home=1, cautious_action=1, wait_action=1)]
ok = True
for c in configs:
    kw = {**base, **c}
    a_env, b_env = old_mod.CQBEnv(**kw), new_mod.CQBEnv(**kw)
    assert a_env.action_space.n == b_env.action_space.n
    rng = np.random.default_rng(1)
    steps = 0
    for ep in range(30):
        oa, _ = a_env.reset(seed=500 + ep)
        ob, _ = b_env.reset(seed=500 + ep)
        same = np.array_equal(oa, ob)
        done = False
        while not done and same:
            act = int(rng.integers(a_env.action_space.n))
            oa, ra, ta, tra, ia = a_env.step(act)
            ob, rb, tb, trb, ib = b_env.step(act)
            same = np.array_equal(oa, ob) and ra == rb and (ta, tra) == (tb, trb)
            done = ta or tra
            steps += 1
        if not same:
            ok = False
            print("  다름!", c, "판", ep, "스텝", a_env.steps)
            break
    print(f"끈 상태 {c}: 행동 {a_env.action_space.n}개, {steps}스텝 비교 → {'같음' if same else '다름'}")

# 켠 상태: 귀환 맵(적 2~4명)에서 경계 자동 이동으로 탐색 → 귀환 단계부터 출발점으로 한 걸음만
env = new_mod.CQBEnv(**{**base, "map_name": "random20_ret_r2", "return_home": 1, "home_action": 1})
print("켠 상태 행동 수:", env.action_space.n, "| 출발점 행동 번호:", env.act_home)
reach = arrive = 0
for ep in range(20):
    env.reset(seed=900 + ep)
    done = False
    while not done:
        a = env.act_home if env.returning else env.act_frontier
        _, _, te, tr, info = env.step(a)
        done = te or tr
    reach += info["returning"] or info["success"]
    arrive += info["success"]
print(f"켠 상태 20판: 귀환 단계 도달 {reach}판, 출발점 도착(성공) {arrive}판")
print("전체:", "통과" if ok else "실패")
