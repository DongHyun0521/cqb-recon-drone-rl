"""고전 규칙(학습 없음) 비교용: 움직이는 적(아는 적·기억 중인 적)이 d칸(맨해튼) 안에 있으면 '조심스러운 경계 이동',
그런 경로가 없으면 '제자리 대기'(mode=wait) 또는 보통 경계 이동(mode=fallback), 적이 멀면 보통 '경계로 한 걸음'.
사용: python hybrid_rule.py <설정용 모델 폴더> <d 목록 예: 0,3,5,8,99> [판 수]"""
import json, os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
from envs import CQBEnv
from envs.cqb_env import ACTIONS
folder, ds = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8"))
kw.update(frontier_action=1, safety_shield=1, enemy_memory=20, cautious_action=1, wait_action=1)
env = CQBEnv(**kw)
for mode in ("wait", "fallback"):
    for d in ds:
        rng = np.random.default_rng(0); succ = shot = 0; steps = []
        for ep in range(n):
            env.reset(seed=10_000 + ep); done = False
            while not done:
                ax, ay = env.agent
                near = any(env.enemies[i].dynamic and abs(ex - ax) + abs(ey - ay) <= d for i, (ex, ey) in env._believed_enemy_positions())
                if near:
                    ok = env._frontier_step_with(env._unsafe_cells(predict=True)) != (0, 0)
                    a = env.act_cautious if ok else (env.act_wait if mode == "wait" else env.act_frontier)
                else:
                    a = env.act_frontier
                if a == env.act_frontier and env._frontier_step() == (0, 0):
                    a = int(rng.integers(len(ACTIONS)))
                _, _, te, tr, info = env.step(a); done = te or tr
            succ += info["success"]; shot += info["shot_down"]; steps += [env.steps] if info["success"] else []
        print(f"규칙 d={d} 막히면 {'대기' if mode == 'wait' else '보통 경계'}: 성공 {succ/n:.0%} | 격추 {shot/n:.0%} | 시간초과 {(n-succ-shot)/n:.0%} | 성공 평균 {np.mean(steps) if steps else float('nan'):.0f}스텝", flush=True)
