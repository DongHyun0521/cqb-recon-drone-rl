"""격추 직전 상황 진단(분석용, Claude 작성): 격추된 판마다
① 격추 스텝: 그 자리에서 다른 움직임(상하좌우·제자리)을 했으면 살았는지(같은 적 움직임으로 재현)
② 들킨 스텝(격추 바로 전 스텝): 들어간 칸이 '예측 위험 칸'(움직이는 적이 다음 스텝에 볼 수 있는 칸)이었는지,
   그 스텝에 안 들키는 움직임이 있었는지
사용: python 실험결과/shot_escape_diag.py <모델 폴더> <ppo|dqn> [판 수]   (cqb_drone 폴더에서 실행)"""
import copy, json, os, sys
from collections import Counter
sys.path.insert(0, os.getcwd())
import numpy as np
from stable_baselines3 import DQN, PPO
from envs import CQBEnv
from envs.cqb_env import ACTIONS

folder, algo = sys.argv[1:3]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8"))
model = (PPO if algo == "ppo" else DQN).load(os.path.join(folder, "final_model"), device="cpu")
env = CQBEnv(**kw); rng = np.random.default_rng(0)
MOVES = {"제자리": (0, 0), **{f"방향{k}": v for k, v in ACTIONS.items()}}


def try_move(state, mv):
    """state(스텝 직전 환경 복사본)에서 방패 없이 mv로 움직였을 때 (격추?, 새로 들킴?)"""
    e2 = copy.deepcopy(state); e2.safety_shield = 0
    before = list(e2.aiming)
    # 원래 행동 번호 대신 직접 이동: 해당 방향 행동 번호 찾기, 제자리는 대기 행동(없으면 벽 쪽 이동 대신 건너뜀)
    if mv == (0, 0):
        if e2.act_wait is None:
            return None
        a = e2.act_wait
    else:
        a = [k for k, v in ACTIONS.items() if v == mv][0]
    _, _, _, _, info = e2.step(a)
    spotted = any(s and not b for s, b in zip(e2.aiming, before))
    return info["shot_down"], spotted


c = Counter(); shots = 0
for ep in range(n):
    obs, _ = env.reset(seed=10_000 + ep); done = False
    prev_state = None
    while not done:
        a = (int(model.predict(obs, deterministic=False)[0]) if algo == "ppo"
             else (int(rng.integers(env.action_space.n)) if rng.random() < 0.1 else int(model.predict(obs, deterministic=True)[0])))
        state = copy.deepcopy(env)
        obs, _, te, tr, info = env.step(a); done = te or tr
        if info["shot_down"]:
            shots += 1
            # ① 격추 스텝에서 살 수 있는 움직임이 있었나
            res = [try_move(state, mv) for mv in MOVES.values()]
            alive = [r for r in res if r is not None and not r[0]]
            c["① 격추 스텝: 살 수 있는 움직임 " + ("있었음" if alive else "없었음")] += 1
            # ② 들킨 스텝(바로 전 스텝)
            if prev_state is not None:
                pred = prev_state._unsafe_cells(predict=True)
                cur = prev_state._unsafe_cells(predict=False)
                dest = state.agent   # 들킨 스텝에 도착한 칸
                c["② 들킨 칸: " + ("지금 위험 칸" if dest in cur else "예측 위험 칸" if dest in pred else "아는 위험 밖")] += 1
                res2 = [try_move(prev_state, mv) for mv in MOVES.values()]
                safe2 = [r for r in res2 if r is not None and not r[0] and not r[1]]
                c["② 들킨 스텝: 안 들키는 움직임 " + ("있었음" if safe2 else "없었음")] += 1
        prev_state = state
print(f"{os.path.basename(folder)} 격추 {shots}판 / {n}판")
for k, v in sorted(c.items()):
    print(f"  {k}: {v} ({v / max(shots, 1):.0%})")
