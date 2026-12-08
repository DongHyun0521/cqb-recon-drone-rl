"""학습된 드론이 맵을 탐색하는 모습을 Pygame 창으로 시연.

사용 예)
    python render_demo.py --model models/ppo_basic10_s0/best_model.zip
    python render_demo.py --model models/dqn_basic10_s0/best_model.zip --fps 4
    python render_demo.py --random
    (최종 시연) python render_demo.py --model models/ppo_random20_ret_r2_cnn_ego_fashmhr5_s0/final_model.zip --mask-home
               python render_demo.py --model models/dqn_random20_ret_r2_cnn_ego_fashmhn3kbr5_s0/final_model.zip --mask-home
               (--seed 10000 이상이면 평가 때와 같은 맵)
    python render_demo.py --model ... --save-gif demo.gif   (창 없이 GIF로 저장)
"""

import argparse

import numpy as np
import pygame
from stable_baselines3 import DQN, PPO

from envs import CQBEnv
from envs.renderer import Renderer
from evaluate import apply_overrides, env_kwargs_for_path


def load_policy(args):
    """(정책 함수, 화면 제목, 환경 설정)을 반환."""
    if args.random:
        rng = np.random.default_rng(args.seed)
        return lambda obs: int(rng.integers(4)), "무작위 정책", dict(map_name=args.map or "basic10")
    algo = DQN if "dqn" in args.model.lower() else PPO
    model = algo.load(args.model, device="cpu")
    policy = lambda obs: int(model.predict(obs, deterministic=not args.stochastic)[0])
    if args.mask_home:
        # (2026-12-04) 최종 평가(ret_diag.py의 PPO stochm, DQN soft1m)와 같은 방식으로 행동을 고름.
        # 탐색 중에는 '출발점으로 한 걸음'을 가림(home_mask.py와 같은 규칙).
        # PPO: 행동 확률에서 가린 행동을 빼고 다시 나눠 뽑기 / DQN: 점수 비례로 고르기 p ∝ exp(Q/T), T = --soft
        import torch
        from home_mask import home_blocked
        rng = np.random.default_rng(args.seed)

        def policy(obs):
            with torch.no_grad():
                t = model.policy.obs_to_tensor(obs)[0]
                if algo is DQN:
                    q = model.policy.q_net(t)[0].cpu().numpy()
                    ok = ~home_blocked(t, len(q))[0].cpu().numpy()
                    p = np.where(ok, np.exp((q - q[ok].max()) / (args.soft or 1.0)), 0.0)
                else:
                    p = model.policy.get_distribution(t).distribution.probs[0].cpu().numpy()
                    p = np.where(~home_blocked(t, len(p))[0].cpu().numpy(), p, 0.0)
            return int(rng.choice(len(p), p=p / p.sum()))
    return policy, f"{algo.__name__}: {args.model}", env_kwargs_for_path(args.model, model, args.map)


def run_window(env, policy, renderer, episodes, seed):
    episode, paused, quit_ = 0, False, False
    while episode < episodes and not quit_:
        obs, _ = env.reset(seed=seed + episode)
        renderer.reset_episode(episode + 1)
        done, hold = False, 0
        while not quit_:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    quit_ = True
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_f:
                        renderer.fog = not renderer.fog
                    elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        renderer.fps = min(60, renderer.fps * 2)
                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        renderer.fps = max(1, renderer.fps // 2)
                    elif event.key == pygame.K_r:
                        obs, _ = env.reset(seed=seed + episode)
                        renderer.reset_episode(episode + 1)
                        done, hold = False, 0
            if not paused and not done:
                obs, _, terminated, truncated, info = env.step(policy(obs))
                renderer.record_step(terminated, truncated, info)
                done = terminated or truncated
            renderer.frame()
            if done:
                hold += 1                      # 결과 화면을 약 2초 보여준 뒤 다음 에피소드
                if hold > renderer.fps * 2:
                    break
        episode += 1


def save_gif(env, policy, renderer, path, seed):
    from PIL import Image

    obs, _ = env.reset(seed=seed)
    renderer.reset_episode(1)
    frames = [renderer.frame()]
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        renderer.record_step(terminated, truncated, info)
        frames.append(renderer.frame())
        done = terminated or truncated
    frames += [frames[-1]] * renderer.fps * 2  # 마지막 장면 2초 유지
    images = [Image.fromarray(f) for f in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=1000 // renderer.fps, loop=0)
    print(f"GIF 저장: {path} ({len(frames)}프레임)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="학습된 모델 경로 (.zip)")
    parser.add_argument("--random", action="store_true", help="무작위 정책으로 시연")
    parser.add_argument("--map", default=None, help="맵 (생략하면 학습 때 맵, 예전 모델은 basic10)")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--fps", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--full-view", action="store_true", help="전체 시점으로 시작 (기본: 드론 시점)")
    parser.add_argument("--save-gif", help="창 대신 GIF 파일로 저장")
    parser.add_argument("--sensor", type=int, default=None, help="드론 센서 반경 (생략하면 학습 때 설정)")
    parser.add_argument("--noise", action="store_true", help="근접 발각 규칙 켜기")
    parser.add_argument("--corners", action="store_true", help="벽 모서리 시야 누수 막기 (block_corners)")
    parser.add_argument("--stochastic", action="store_true", help="확률적으로 행동 (PPO 시연용)")
    parser.add_argument("--mask-home", action="store_true",
                        help="최종 평가와 같은 방식: 탐색 중 '출발점으로 한 걸음' 가림, PPO 확률적 / DQN 점수 비례")
    parser.add_argument("--soft", type=float, default=1.0, help="--mask-home일 때 DQN 점수 비례 온도 (최종 평가는 1)")
    args = parser.parse_args()
    if not args.random and not args.model:
        parser.error("--model 또는 --random 중 하나를 지정하세요")

    policy, title, env_kwargs = load_policy(args)
    apply_overrides(env_kwargs, args)
    env = CQBEnv(**env_kwargs)
    renderer = Renderer(env, mode="rgb_array" if args.save_gif else "human", fps=args.fps)
    renderer.title = title
    renderer.fog = not args.full_view

    if args.save_gif:
        save_gif(env, policy, renderer, args.save_gif, args.seed)
    else:
        run_window(env, policy, renderer, args.episodes, args.seed)
    renderer.close()
