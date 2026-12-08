"""확장 2번(창문 + 실외 출발 + 귀환) 학습 전 점검: 학습 없이 규칙만으로 N판 (Claude 작성, 2026-11-28).
맵 random20_ret_r2, return_home=1(탐색 목표 달성 후 출발점 도착 = 성공), home_action=1('출발점으로 한 걸음').
정책: classic(탐색 = 경계로 한 걸음, 귀환 = 출발점으로 한 걸음) / hybrid(탐색 중 움직이는 적을 알면 조심 이동)
사용: python 실험결과/rule_return.py <classic|hybrid> [판 수]"""
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import numpy as np

from envs import CQBEnv
from envs.cqb_env import ACTIONS

policy = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
kw = dict(map_name="random20_ret_r2", obs_mode="ego", sensor_radius=3, noise_detect=1, block_corners=1, obs_uint8=1,
          shot_delay=1, noise_aim=1, max_steps=800, target_relative=1, target_explore=0.95, min_safe_explore=0.9,
          shot_remaining_penalty=1, frontier_action=1, safety_shield=1, enemy_memory=20, cautious_action=1,
          wait_action=1, return_home=1, home_action=1)
env = CQBEnv(**kw)
rng = np.random.default_rng(0)
succ = shot_explore = shot_return = to_explore = to_return = 0
steps, ret_steps = [], []
t0 = time.time()
for ep in range(n):
    env.reset(seed=10_000 + ep)
    done, ret_at = False, None
    while not done:
        if env.returning:
            if ret_at is None:
                ret_at = env.steps
            a = env.act_home
        else:
            a = env.act_frontier
            if policy == "hybrid":
                near = any(env.enemies[i].dynamic for i, _ in env._believed_enemy_positions())
                if near and env._frontier_step_with(env._unsafe_cells(predict=True)) != (0, 0):
                    a = env.act_cautious
            if a == env.act_frontier and env._frontier_step() == (0, 0):
                a = int(rng.integers(len(ACTIONS)))
        _, _, te, tr, info = env.step(a)
        done = te or tr
    if info["success"]:
        succ += 1
        steps.append(env.steps)
        ret_steps.append(env.steps - ret_at)
    elif info["shot_down"]:
        shot_return += ret_at is not None
        shot_explore += ret_at is None
    else:
        to_return += ret_at is not None
        to_explore += ret_at is None
print(f"[귀환 {policy}] {n}판 ({time.time() - t0:.0f}초): 성공 {succ / n:.0%} | "
      f"격추 {(shot_explore + shot_return) / n:.0%} (탐색 중 {shot_explore}, 귀환 중 {shot_return}) | "
      f"시간초과 {(to_explore + to_return) / n:.0%} (탐색 중 {to_explore}, 귀환 중 {to_return}) | "
      f"성공 평균 {np.mean(steps) if steps else float('nan'):.0f}스텝 (그중 귀환 {np.mean(ret_steps) if ret_steps else float('nan'):.0f}스텝)",
      flush=True)
