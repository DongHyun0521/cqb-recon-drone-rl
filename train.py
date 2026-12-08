"""DQN / PPO 학습 스크립트 (Stable-Baselines3).

사용 예)
    python train.py --algo ppo --timesteps 200000 --seed 0
    python train.py --algo dqn --timesteps 200000 --seed 0
    python train.py --algo ppo --map random10 --net cnn --obs ego --timesteps 1000000
    python train.py --algo dqn --map random20_dyn --net cnn --obs ego --device cuda \
        --env-kw sensor_radius=3,noise_detect=1,block_corners=1,obs_uint8=1,max_steps=600 --tag v1
학습 곡선 보기)
    tensorboard --logdir logs
"""

import argparse
import json
import os

import numpy as np
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import LinearSchedule

from envs import CQBEnv
from evaluate import ENV_KWARGS_FILE, evaluate, format_metrics, model_policy
from networks import GridCNN


class EpisodeStatsCallback(BaseCallback):
    """끝난 에피소드의 탐색률/성공/격추 비율을 TensorBoard에 기록."""

    def __init__(self):
        super().__init__()
        self.buffer = []

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.buffer.append((info["explore_ratio"], info["success"], info["shot_down"]))
        if len(self.buffer) >= 20:
            arr = np.array(self.buffer, dtype=float)
            self.logger.record("cqb/explore_ratio", arr[:, 0].mean())
            self.logger.record("cqb/success_rate", arr[:, 1].mean())
            self.logger.record("cqb/shot_rate", arr[:, 2].mean())
            self.buffer.clear()
        return True


def linear_schedule(initial):
    """학습 진행(progress_remaining: 1→0)에 따라 학습률을 선형으로 줄임 → 후반 정책 붕괴 완화."""
    return lambda progress_remaining: progress_remaining * initial


def home_mask_classes(algo, boltzmann=0, temp_start=1.0, temp_end=0.1):
    """--home-mask 1일 때 쓸 (정책, 알고리즘) 클래스 (home_mask.py, 2026-11-30)."""
    from home_mask import BoltzmannHomeDQN, HomeMaskCnnPolicy, HomeMaskDQN, HomeMaskPPOPolicy
    if algo == "ppo":
        return HomeMaskPPOPolicy, PPO
    cls = BoltzmannHomeDQN if boltzmann else HomeMaskDQN
    cls.temp_start, cls.temp_end = temp_start, temp_end
    return HomeMaskCnnPolicy, cls


def build_model(algo, net, env, seed, logdir, device, ent_coef=0.01, dqn_lr=1e-4, dqn_target_update=1_000,
                gamma=0.99, dqn_n_steps=1, dqn_dueling=0, dqn_double=0, dqn_mask_walls=0,
                home_mask=0, dqn_boltzmann=0, temp_start=1.0, temp_end=0.1):
    if net == "cnn":
        # PPO와 DQN 모두 같은 CNN 특징 추출기 + 같은 크기의 출력층 → 동일 조건 비교
        # 관측이 uint8(0~255)이면 신경망에 넣기 전에 255로 나눠 0~1로 맞춤
        policy, policy_kwargs = "CnnPolicy", dict(
            features_extractor_class=GridCNN, features_extractor_kwargs=dict(features_dim=256),
            net_arch=[256], normalize_images=env.observation_space.dtype == np.uint8,
        )
    else:
        policy, policy_kwargs = "MlpPolicy", dict(net_arch=[256, 256])

    if home_mask:
        if net != "cnn":
            raise ValueError("--home-mask는 --net cnn --obs ego에서만 지원")
        hm_policy, hm_cls = home_mask_classes(algo, dqn_boltzmann, temp_start, temp_end)
        if algo == "ppo":
            policy = hm_policy
    if algo == "ppo":
        return PPO(
            policy, env, seed=seed, verbose=0, device=device, tensorboard_log=logdir,
            n_steps=256, batch_size=256, n_epochs=10, learning_rate=linear_schedule(3e-4),
            gamma=gamma, gae_lambda=0.95, ent_coef=ent_coef, policy_kwargs=policy_kwargs,
        )
    # 두 옵션 모두 끄면 기존과 같은 DQN + "CnnPolicy" 그대로 (Claude 추가, 2026-11-24)
    dqn_cls = DQN
    if dqn_dueling or dqn_double:
        from dqn_extras import DoubleDQN, DuelingCnnPolicy
        if dqn_dueling:
            if net != "cnn":
                raise ValueError("--dqn-dueling은 --net cnn에서만 지원")
            policy = DuelingCnnPolicy
        if dqn_double:
            dqn_cls = DoubleDQN
    if dqn_mask_walls:
        from dqn_extras import MaskedCnnPolicy, MaskedDoubleDQN, MaskedDQN, MaskedDuelingCnnPolicy
        if net != "cnn":
            raise ValueError("--dqn-mask-walls는 --net cnn --obs ego에서만 지원")
        policy = MaskedDuelingCnnPolicy if dqn_dueling else MaskedCnnPolicy
        dqn_cls = MaskedDoubleDQN if dqn_double else MaskedDQN
    if home_mask:
        if dqn_dueling or dqn_double or dqn_mask_walls:
            raise ValueError("--home-mask는 아직 --dqn-dueling/--dqn-double/--dqn-mask-walls와 함께 못 씀")
        policy, dqn_cls = hm_policy, hm_cls
    return dqn_cls(
        policy, env, seed=seed, verbose=0, device=device, tensorboard_log=logdir,
        buffer_size=100_000, learning_starts=5_000, batch_size=128, learning_rate=dqn_lr,
        gamma=gamma, train_freq=4, target_update_interval=dqn_target_update,
        exploration_fraction=0.3, exploration_final_eps=0.05, policy_kwargs=policy_kwargs,
        n_steps=dqn_n_steps,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    parser.add_argument("--map", default="basic10")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--net", choices=["mlp", "cnn"], default="mlp", help="신경망 구조")
    parser.add_argument("--obs", choices=["global", "ego"], default="global",
                        help="관측 방식: global=맵 좌표 그대로, ego=드론 중심으로 이동한 지도")
    parser.add_argument("--device", default="cpu", help="cpu / cuda / auto")
    parser.add_argument("--ent-coef", type=float, default=0.01,
                        help="PPO 엔트로피 계수 (클수록 행동을 골고루 시도, 작을수록 확신 있는 정책)")
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="할인율: 먼 미래 보상을 지금 얼마나 크게 칠지 (클수록 먼 목표를 중시, 처음부터 학습할 때만 적용)")
    parser.add_argument("--env-kw", default="",
                        help="환경 설정 덮어쓰기, 예: r_shot=-30,sensor_radius=3")
    parser.add_argument("--init-model", default="",
                        help="이어서 학습할 모델 경로 (커리큘럼: 쉬운 맵에서 학습한 모델로 어려운 맵 학습 시작)")
    parser.add_argument("--resume", action="store_true",
                        help="끊긴 학습 재개: --init-model 체크포인트의 스텝 수·학습률·탐험률 일정을 그대로 이어감 "
                             "(--timesteps는 '전체 목표 스텝 수', 같은 --map/--tag로 실행)")
    parser.add_argument("--eps-start", type=float, default=None,
                        help="DQN 커리큘럼 이어 학습 시 탐험률 시작값 (기본은 1.0부터 다시 → 앞 단계에서 배운 행동이 묻힘)")
    parser.add_argument("--dqn-lr", type=float, default=1e-4, help="DQN 학습률 (20×20 Q값 발산 대응용)")
    parser.add_argument("--dqn-target-update", type=int, default=1_000,
                        help="DQN 목표 신경망 갱신 간격(스텝). 클수록 정답 기준이 덜 흔들려 Q값 발산이 줄어듦")
    parser.add_argument("--dqn-n-steps", type=int, default=1,
                        help="DQN n스텝 학습: 1보다 크면 n스텝 동안의 보상을 묶어 목표값을 계산 (Rainbow의 다단계 학습, "
                             "Hessel et al. 2018). 먼 미래 보상이 더 빨리 전달됨. 1 = 기존")
    parser.add_argument("--dqn-dueling", type=int, default=0,
                        help="1이면 DQN 출력층을 가치·이점 분리 구조로 (Wang et al. 2016, dqn_extras.py). 0 = 기존")
    parser.add_argument("--dqn-double", type=int, default=0,
                        help="1이면 이중 DQN 목표값 (van Hasselt et al. 2016, dqn_extras.py). 0 = 기존")
    parser.add_argument("--dqn-mask-walls", type=int, default=0,
                        help="1이면 관측상 아는 벽·닫힌 문으로 가는 이동 행동을 고르기·목표값에서 뺌 "
                             "(행동 제거, Zahavy et al. 2018, dqn_extras.py). --obs ego 전용. 0 = 기존")
    parser.add_argument("--home-mask", type=int, default=0,
                        help="1이면 탐색 중에는 '출발점으로 한 걸음'(마지막 행동)을 고르기·학습 목표값에서 뺌 "
                             "(PPO·DQN 공통, home_mask.py, 환경 home_only_returning=1과 함께). 0 = 기존")
    parser.add_argument("--dqn-boltzmann", type=int, default=0,
                        help="1이면 DQN 탐험을 '무작위 ε%%' 대신 점수 비례 확률 p∝exp(Q/T)로 (--home-mask 1 필요). 0 = 기존")
    parser.add_argument("--dqn-temp-start", type=float, default=1.0, help="점수 비례 탐험 온도 시작값")
    parser.add_argument("--dqn-temp-end", type=float, default=0.1,
                        help="점수 비례 탐험 온도 끝값 (학습 앞 30%% 동안 줄인 뒤 유지)")
    parser.add_argument("--eval-episodes", type=int, default=30, help="학습 중 최고 모델을 고를 때 평가할 에피소드 수")
    parser.add_argument("--eval-freq", type=int, default=10_000, help="학습 중 평가 주기 (스텝)")
    parser.add_argument("--tag", default="", help="실행 이름에 붙일 버전 표시 (예: v2). 동시에 돌리는 실행끼리 저장 폴더가 겹치지 않게 함")
    args = parser.parse_args()
    if args.dqn_mask_walls and args.obs != "ego":
        parser.error("--dqn-mask-walls는 --obs ego(드론이 정중앙인 관측)에서만 쓸 수 있습니다")

    env_kwargs = dict(map_name=args.map, obs_mode=args.obs)
    for item in filter(None, args.env_kw.split(",")):
        key, value = item.split("=")
        env_kwargs[key.strip()] = float(value) if "." in value or key.strip().startswith("r_") else int(value)
    # PPO는 환경 8개를 동시에 돌려 경험을 모으고, DQN은 1개 환경 + 리플레이 버퍼를 사용
    n_envs = 8 if args.algo == "ppo" else 1
    env = make_vec_env(CQBEnv, n_envs=n_envs, seed=args.seed, env_kwargs=env_kwargs)

    # 기존 실행(MLP+global)은 예전 이름 그대로 유지
    suffix = "" if (args.net, args.obs) == ("mlp", "global") else f"_{args.net}_{args.obs}"
    if args.tag:
        suffix += f"_{args.tag}"
    run_name = f"{args.algo}_{args.map}{suffix}_s{args.seed}"
    if args.init_model:
        # 커리큘럼: 앞 단계 모델의 신경망을 그대로 가져와 새 환경에서 이어서 학습 (관측 크기가 같아야 함)
        algo_cls = PPO if args.algo == "ppo" else DQN
        if args.algo == "dqn" and args.dqn_double:
            from dqn_extras import DoubleDQN
            algo_cls = DoubleDQN  # 이어 학습도 이중 DQN 목표값 유지 (분리 구조는 저장된 신경망에 들어 있음)
        if args.algo == "dqn" and args.dqn_mask_walls:
            from dqn_extras import MaskedDoubleDQN, MaskedDQN
            algo_cls = MaskedDoubleDQN if args.dqn_double else MaskedDQN
        custom = None
        if args.home_mask:
            # 기존 모델을 불러와도 정책만 가림 버전으로 바꿈 (신경망 파라미터는 그대로)
            hm_policy, algo_cls = home_mask_classes(args.algo, args.dqn_boltzmann, args.dqn_temp_start,
                                                    args.dqn_temp_end)
            custom = {"policy_class": hm_policy}
        model = algo_cls.load(args.init_model, env=env, device=args.device, tensorboard_log="logs",
                              custom_objects=custom)
        if args.algo == "dqn":
            if args.eps_start is not None:
                # 탐험률 일정을 새 시작값으로 다시 만듦 (끝값·감소 구간 비율은 그대로)
                model.exploration_initial_eps = args.eps_start
                model.exploration_schedule = LinearSchedule(
                    args.eps_start, model.exploration_final_eps, model.exploration_fraction)
            if args.resume:
                # 리플레이 버퍼는 체크포인트에 없으므로 다시 5,000 스텝 모은 뒤 학습 시작
                model.learning_starts = model.num_timesteps + 5_000
            else:
                # 새 단계는 스텝 수가 0부터 다시 시작 → 이어 학습 때 저장된 큰 learning_starts(예: 3,005,000)가
                # 남아 있으면 그 스텝까지 신경망 갱신이 전혀 일어나지 않음 (2026-11-18 e1 실험에서 발견)
                model.learning_starts = 5_000
    else:
        model = build_model(args.algo, args.net, env, args.seed, logdir="logs", device=args.device,
                            ent_coef=args.ent_coef, dqn_lr=args.dqn_lr, dqn_target_update=args.dqn_target_update,
                            gamma=args.gamma, dqn_n_steps=args.dqn_n_steps,
                            dqn_dueling=args.dqn_dueling, dqn_double=args.dqn_double,
                            dqn_mask_walls=args.dqn_mask_walls, home_mask=args.home_mask,
                            dqn_boltzmann=args.dqn_boltzmann, temp_start=args.dqn_temp_start,
                            temp_end=args.dqn_temp_end)

    # 학습 중 주기적으로 평가해서 가장 좋았던 시점의 모델을 따로 저장 (마지막 모델이 붕괴해도 보존)
    best_dir = os.path.join("models", run_name)
    # 평가 · 시연 때 같은 환경 설정을 자동으로 쓰도록 저장
    os.makedirs(best_dir, exist_ok=True)
    with open(os.path.join(best_dir, ENV_KWARGS_FILE), "w", encoding="utf-8") as f:
        json.dump(env_kwargs, f, ensure_ascii=False, indent=2)
    eval_env = make_vec_env(CQBEnv, n_envs=1, seed=args.seed + 1000, env_kwargs=env_kwargs)
    eval_cb = EvalCallback(eval_env, n_eval_episodes=args.eval_episodes, eval_freq=max(args.eval_freq // n_envs, 1),
                           best_model_save_path=best_dir, log_path=best_dir,
                           deterministic=True, verbose=0)

    # 장기 학습이 중간에 끊겨도 이어서 학습할 수 있도록 20만 스텝마다 저장 (--init-model로 이어가기)
    ckpt_cb = CheckpointCallback(save_freq=max(200_000 // n_envs, 1), save_path=os.path.join(best_dir, "checkpoints"),
                                 name_prefix="ckpt")
    if args.resume:
        if not args.init_model:
            parser.error("--resume에는 --init-model(이어갈 체크포인트)이 필요합니다")
        remaining = args.timesteps - model.num_timesteps
        print(f"이어 학습: {model.num_timesteps:,} 스텝부터 {args.timesteps:,} 스텝까지 ({remaining:,} 스텝 남음)")
        model.learn(total_timesteps=remaining, tb_log_name=run_name, reset_num_timesteps=False,
                    callback=[EpisodeStatsCallback(), eval_cb, ckpt_cb], progress_bar=True)
    else:
        model.learn(total_timesteps=args.timesteps, tb_log_name=run_name,
                    callback=[EpisodeStatsCallback(), eval_cb, ckpt_cb], progress_bar=True)

    model.save(os.path.join(best_dir, "final_model"))
    print(f"모델 저장: {best_dir}/best_model.zip, {best_dir}/final_model.zip")
    print("[평가: 마지막 모델]", format_metrics(evaluate(model_policy(model), env_kwargs)))
    best = type(model).load(os.path.join(best_dir, "best_model"), device="cpu")
    print("[평가: 최고 모델]  ", format_metrics(evaluate(model_policy(best), env_kwargs)))
