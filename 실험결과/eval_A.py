"""A 실험(보상·센서) 평가: 학습에 쓰지 않은 건물 200개, PPO 마지막 모델(결정적·확률적), DQN 최고 모델(결정적)."""
import sys

sys.path.insert(0, ".")
from stable_baselines3 import DQN, PPO  # noqa: E402

from evaluate import env_kwargs_for, evaluate, format_metrics, model_policy  # noqa: E402

SENSOR = {"shot30": 2, "sensor3": 3, "shot30sensor3": 3, "v3": 2}
tags = sys.argv[1:] or ["shot30", "sensor3", "shot30sensor3"]
for tag in tags:
    for algo, cls, name, modes in (("ppo", PPO, "final_model", (False, True)), ("dqn", DQN, "best_model", (True,))):
        path = f"models/{algo}_random10_cnn_ego_{tag}_s0/{name}.zip"
        model = cls.load(path, device="cpu")
        kw = env_kwargs_for(model, "random10")
        kw["sensor_radius"] = SENSOR[tag]
        for det in modes:
            m = format_metrics(evaluate(model_policy(model, det), kw, episodes=200))
            print(f"[{tag}] {algo.upper()} {'결정적' if det else '확률적'}: {m}")
