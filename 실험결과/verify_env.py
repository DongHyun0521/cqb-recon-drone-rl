import time
import torch
import gymnasium as gym
import stable_baselines3 as sb3
from stable_baselines3 import PPO, DQN
from gymnasium.utils.env_checker import check_env
import matplotlib
matplotlib.use("Agg")
import pygame

print("torch", torch.__version__, "| cuda build", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0), "| capability:", torch.cuda.get_device_capability(0))
    print("arch list:", torch.cuda.get_arch_list())
    a = torch.randn(2048, 2048, device="cuda")
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(20):
        b = a @ a
    torch.cuda.synchronize()
    print(f"GPU matmul OK ({time.time() - t:.3f}s for 20x 2048^2)")

print("gymnasium", gym.__version__, "| sb3", sb3.__version__, "| pygame", pygame.version.ver, "| matplotlib", matplotlib.__version__)

env = gym.make("CartPole-v1")
check_env(env.unwrapped)
print("check_env OK")

for algo in (PPO, DQN):
    t = time.time()
    model = algo("MlpPolicy", env, device="cpu", verbose=0, seed=0)
    model.learn(total_timesteps=5000)
    dt = time.time() - t
    print(f"{algo.__name__} 5000 steps on CPU: {dt:.1f}s ({5000 / dt:.0f} steps/s)")
env.close()
print("ALL OK")
