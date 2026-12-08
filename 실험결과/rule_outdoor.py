"""확장 1번(창문 + 실외 출발) 학습 전 점검: 학습 없이 규칙만으로 100판 (Claude 작성, 2026-11-28).
맵 random20_ret_r2(적 시야 2칸, 2~4명, 실외 테두리·창문·정문), 실외 출발(start_outside), 나머지 설정은 PPO 1번(fashmcw)과 같음.
정책: random(상하좌우 무작위) / classic(항상 '경계로 한 걸음') / hybrid(움직이는 적이 가까우면 조심 이동, 막히면 보통 경계)
사용: python 실험결과/rule_outdoor.py <random|classic|hybrid> [판 수] [맵 이름]"""
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import numpy as np

from envs import CQBEnv
from envs.cqb_env import ACTIONS, OUTSIDE

policy = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
map_name = sys.argv[3] if len(sys.argv) > 3 else "random20_ret_r2"
kw = dict(map_name=map_name, obs_mode="ego", sensor_radius=3, noise_detect=1, block_corners=1, obs_uint8=1,
          shot_delay=1, noise_aim=1, max_steps=800, target_relative=1, target_explore=0.95, min_safe_explore=0.9,
          shot_remaining_penalty=1, frontier_action=1, safety_shield=1, enemy_memory=20, cautious_action=1,
          wait_action=1)
if map_name.startswith("random20_ret"):
    kw["start_outside"] = 1
env = CQBEnv(**kw)
rng = np.random.default_rng(0)
succ = shot = 0
steps, explore, entered, first_in, outside_share, n_enemies = [], [], [], [], [], []
t0 = time.time()
for ep in range(n):
    env.reset(seed=10_000 + ep)
    n_enemies.append(len(env.enemies))
    done, inside_at, out_steps = False, None, 0
    while not done:
        if policy == "random":
            a = int(rng.integers(len(ACTIONS)))
        else:
            a = env.act_frontier
            if policy == "hybrid":
                ax, ay = env.agent
                near = any(env.enemies[i].dynamic and abs(ex - ax) + abs(ey - ay) <= 99
                           for i, (ex, ey) in env._believed_enemy_positions())
                if near and env._frontier_step_with(env._unsafe_cells(predict=True)) != (0, 0):
                    a = env.act_cautious
            if a == env.act_frontier and env._frontier_step() == (0, 0):
                a = int(rng.integers(len(ACTIONS)))   # 갈 경계가 없으면 무작위 한 걸음 (hybrid_rule.py와 같음)
        _, _, te, tr, info = env.step(a)
        done = te or tr
        x, y = env.agent
        if env.grid[y, x] == OUTSIDE:
            out_steps += 1
        elif inside_at is None:
            inside_at = env.steps
    succ += info["success"]
    shot += info["shot_down"]
    if info["success"]:
        steps.append(env.steps)
    explore.append(info["explore_ratio"])
    entered.append(inside_at is not None)
    if inside_at is not None:
        first_in.append(inside_at)
    outside_share.append(out_steps / env.steps)
print(f"[{policy}] {map_name} {n}판 (적 평균 {np.mean(n_enemies):.1f}명, {time.time() - t0:.0f}초): "
      f"성공 {succ / n:.0%} | 격추 {shot / n:.0%} | 시간초과 {(n - succ - shot) / n:.0%} | "
      f"탐색률 평균 {np.mean(explore):.1%} | 성공 평균 {np.mean(steps) if steps else float('nan'):.0f}스텝 | "
      f"건물 진입 {np.mean(entered):.0%} (처음 들어간 스텝 평균 {np.mean(first_in) if first_in else float('nan'):.0f}) | "
      f"실외에 있던 스텝 비율 {np.mean(outside_share):.0%}", flush=True)
