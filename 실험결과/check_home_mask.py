"""home_mask.py 동작 확인 (Claude 작성, 2026-11-30). 학습 없음.
1) 환경: home_only_returning=1이면 탐색 중 출발점 행동 = 제자리
2) home_blocked가 env.returning과 일치하는지 (여러 판, 무작위 행동으로 귀환 단계까지 강제로 보내 확인)
3) 기존 PPO 귀환 모델을 가림 정책으로 불러와: 탐색 중 출발점 확률 0, 귀환 중 확률 그대로(가리기 전과 같음)
4) BoltzmannHomeDQN: 탐험 행동에 탐색 중 출발점이 한 번도 안 나옴, 온도 일정"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from envs import CQBEnv
from home_mask import BoltzmannHomeDQN, HomeMaskCnnPolicy, HomeMaskPPOPolicy, home_blocked
from networks import GridCNN

F = "models/ppo_random20_ret_r2_cnn_ego_fashmh_s0"
kw = json.load(open(os.path.join(F, "env_kwargs.json"), encoding="utf-8"))
kw["home_only_returning"] = 1
env = CQBEnv(**kw)
A = env.action_space.n
assert env.act_home == A - 1, "출발점 행동이 마지막 번호가 아님"

# 1) 제자리
obs, _ = env.reset(seed=1)
for _ in range(3):
    obs, *_ = env.step(4)  # 경계로 몇 걸음
pos = env.agent
env.step(env.act_home)
print("1) 탐색 중 출발점 행동 → 제자리:", env.agent == pos)

# 2) 가림 = 귀환 여부, 3) PPO 확률
ppo_old = PPO.load(os.path.join(F, "final_model"), device="cpu")
ppo_new = PPO.load(os.path.join(F, "final_model"), device="cpu", custom_objects={"policy_class": HomeMaskPPOPolicy})
mism, n_ret, n_exp, max_home_exp, max_diff_ret = 0, 0, 0, 0.0, 0.0
for ep in range(6):
    obs, _ = env.reset(seed=500 + ep)
    done = False
    while not done:
        m = home_blocked(obs[None], A)[0].numpy()
        mism += m[A - 1] != (not env.returning)
        t = ppo_new.policy.obs_to_tensor(obs)[0]
        with th.no_grad():
            p_new = ppo_new.policy.get_distribution(t).distribution.probs[0].numpy()
            p_old = ppo_old.policy.get_distribution(t).distribution.probs[0].numpy()
        if env.returning:
            n_ret += 1
            max_diff_ret = max(max_diff_ret, float(np.abs(p_new - p_old).max()))
        else:
            n_exp += 1
            max_home_exp = max(max_home_exp, float(p_new[A - 1]))
        a = int(np.random.default_rng(ep).choice(A, p=p_new)) if False else int(ppo_new.predict(obs)[0])
        obs, _, te, tr, _ = env.step(a)
        done = te or tr
print(f"2) 가림과 귀환 여부 불일치 {mism}번 (탐색 {n_exp}스텝, 귀환 {n_ret}스텝)")
print(f"3) PPO 탐색 중 출발점 확률 최대 {max_home_exp:.2e} | 귀환 중 가리기 전후 확률 차이 최대 {max_diff_ret:.2e}")

# PPO evaluate_actions가 돌아가는지 (학습 경로)
t = ppo_new.policy.obs_to_tensor(np.stack([obs, obs]))[0]
v, lp, ent = ppo_new.policy.evaluate_actions(t, th.tensor([0, 1]))
print("   PPO evaluate_actions 정상:", bool(th.isfinite(lp).all() and th.isfinite(ent).all()))

# 4) DQN 탐험
venv = make_vec_env(CQBEnv, n_envs=1, seed=0, env_kwargs=kw)
pk = dict(features_extractor_class=GridCNN, features_extractor_kwargs=dict(features_dim=256), net_arch=[256],
          normalize_images=True)
dqn = BoltzmannHomeDQN(HomeMaskCnnPolicy, venv, learning_starts=100, buffer_size=2000, batch_size=32,
                       exploration_fraction=0.3, policy_kwargs=pk, device="cpu", n_steps=3, seed=0)
dqn.learn(total_timesteps=600)
print(f"4) DQN 600스텝 학습 OK | 갱신 {dqn._n_updates}회 | 온도 {dqn.temperature():.3f} (끝값 0.1 기대)")
bad = 0
for ep in range(3):
    obs, _ = env.reset(seed=900 + ep)
    done = False
    while not done:
        dqn.num_timesteps = 10_000  # 학습 시작 이후 상태처럼
        a = int(dqn._explore_actions(obs[None])[0])
        bad += (a == A - 1) and not env.returning
        obs, _, te, tr, _ = env.step(a)
        done = te or tr
print(f"   점수 비례 탐험 중 탐색 단계에 출발점 행동을 고른 횟수: {bad}")
