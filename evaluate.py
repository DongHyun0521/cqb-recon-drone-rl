"""학습된 모델(또는 무작위 정책)을 같은 조건에서 평가: 탐색률, 완료시간, 실패율.

사용 예)
    python evaluate.py --model models/ppo_basic10_s0/best_model.zip
    python evaluate.py --model models/ppo_random10_s0/best_model.zip --map random10
    python evaluate.py --random --map random10
"""

import argparse
import json
import os

import numpy as np
from stable_baselines3 import DQN, PPO

from envs import CQBEnv

ENV_KWARGS_FILE = "env_kwargs.json"   # train.py가 모델 폴더에 저장하는 환경 설정


def evaluate(policy, env_kwargs=None, episodes=100, seed_offset=10_000, deterministic=True):
    """policy(obs) -> action. 평가용 시드는 학습과 겹치지 않게 seed_offset부터 사용."""
    env = CQBEnv(**(env_kwargs or {}))
    rows = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(policy(obs))
            done = terminated or truncated
        rows.append({
            "explore": info["explore_ratio"],
            "success": info["success"],
            "shot_down": info["shot_down"],
            "timeout": truncated,
            "steps": info["steps"],
        })
    env.close()

    success_steps = [r["steps"] for r in rows if r["success"]]
    return {
        "explore_ratio": float(np.mean([r["explore"] for r in rows])),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "fail_rate": float(np.mean([not r["success"] for r in rows])),
        "shot_rate": float(np.mean([r["shot_down"] for r in rows])),
        "timeout_rate": float(np.mean([r["timeout"] for r in rows])),
        "completion_steps": float(np.mean(success_steps)) if success_steps else float("nan"),
    }


def format_metrics(m):
    return (f"탐색률 {m['explore_ratio']:.1%} | 성공 {m['success_rate']:.1%} | 실패 {m['fail_rate']:.1%} "
            f"(격추 {m['shot_rate']:.1%}, 시간초과 {m['timeout_rate']:.1%}) | "
            f"완료시간(성공 시 평균 스텝) {m['completion_steps']:.1f}")


def model_policy(model, deterministic=True):
    return lambda obs: int(model.predict(obs, deterministic=deterministic)[0])


def env_kwargs_for(model, map_name):
    """모델의 관측 크기를 보고 학습 때 쓴 관측 방식(global/ego)을 맞춰 준다."""
    global_shape = CQBEnv(map_name=map_name).observation_space.shape
    obs_mode = "global" if model.observation_space.shape == global_shape else "ego"
    return dict(map_name=map_name, obs_mode=obs_mode)


def env_kwargs_for_path(model_path, model, map_name=None):
    """모델 폴더에 학습 때의 환경 설정(env_kwargs.json)이 있으면 그대로 쓰고, 없으면(예전 모델) 관측 크기로 추정.
    map_name을 주면 맵만 바꿔서 평가한다."""
    path = os.path.join(os.path.dirname(model_path), ENV_KWARGS_FILE)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            kwargs = json.load(f)
        if map_name:
            kwargs["map_name"] = map_name
        return kwargs
    return env_kwargs_for(model, map_name or "basic10")


def apply_overrides(env_kwargs, args):
    """명령줄 옵션(--sensor, --noise, --corners)으로 환경 설정을 덮어쓴다 (지정한 것만)."""
    if args.sensor is not None:
        env_kwargs["sensor_radius"] = args.sensor
    if args.noise:
        env_kwargs["noise_detect"] = True
    if args.corners:
        env_kwargs["block_corners"] = True
    return env_kwargs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="저장된 모델 경로 (.zip)")
    parser.add_argument("--random", action="store_true", help="무작위 정책 평가 (비교 기준선)")
    parser.add_argument("--map", default=None, help="평가할 맵 (생략하면 학습 때 맵, 예전 모델은 basic10)")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--sensor", type=int, default=None, help="드론 센서 반경 (생략하면 학습 때 설정)")
    parser.add_argument("--noise", action="store_true", help="근접 발각 규칙 켜기")
    parser.add_argument("--corners", action="store_true", help="벽 모서리 시야 누수 막기 (block_corners)")
    parser.add_argument("--stochastic", action="store_true", help="확률적으로 행동 (PPO 평가용)")
    args = parser.parse_args()

    if args.random:
        rng = np.random.default_rng(0)
        policy = lambda obs: int(rng.integers(4))
        env_kwargs = dict(map_name=args.map or "basic10")
    else:
        algo = DQN if "dqn" in args.model.lower() else PPO
        model = algo.load(args.model, device="cpu")
        policy = model_policy(model, deterministic=not args.stochastic)
        env_kwargs = env_kwargs_for_path(args.model, model, args.map)
    apply_overrides(env_kwargs, args)
    print(format_metrics(evaluate(policy, env_kwargs, episodes=args.episodes)))
