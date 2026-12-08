"""귀환 임무 개선 (Claude 작성, 2026-11-30). train.py --home-mask 1, --dqn-boltzmann 1로 켬. 끄면 기존과 완전히 같음.

배경(실험결과/ret_dqn_diag_*.txt, ev_ret1_mask_*.txt):
  귀환 DQN은 탐색 중에도 '출발점으로 한 걸음'을 17~18% 골라 입구 밖으로 끌려 나감(PPO 2%).
  평가 때만 이 행동을 가려도 DQN 성공률 5.3% → 13.3%. 하지만 학습 중 귀환 단계를 거의 겪지 못해
  귀환 단계 도착률이 24~50%(PPO 92~96%)에 그침.

1) 출발점 행동 가리기 (--home-mask 1, PPO·DQN 공통, 환경 home_only_returning=1과 함께 씀)
   관측의 '귀환 중' 채널(CH_RETURNING, 드론 위치인 정중앙 칸)이 0이면 마지막 행동(출발점으로 한 걸음)을 뺌.
   - DQN: 최선 행동 고르기, 탐험, 학습 목표값(다음 상태 최댓값) 모두에서 뺌 (dqn_extras.py '벽 행동 가리기'와 같은 방식)
   - PPO: 행동 확률을 만들 때 그 행동의 점수를 매우 작게 → 확률 0. 학습(로그 확률·엔트로피)도 가린 분포로 계산
   관측에 이미 있는 정보(지금 귀환 단계인지)만 쓰므로 드론이 모르는 걸 알려 주지 않음.

2) 점수 비례 확률 탐험 (--dqn-boltzmann 1, DQN만. Boltzmann/softmax 탐험, Sutton & Barto 2018 2.8절·13장)
   기존 '무작위 행동 ε%' 대신 p(a) ∝ exp(Q(s,a)/T). 온도 T는 학습 앞 30% 동안 시작값 → 끝값으로 줄이고 그 뒤 유지.
   점수가 비슷한 행동끼리는 고르게, 확실히 나쁜 행동(예: 벽 박기)은 덜 시도함.
   배경: 평가 때 이 방식으로 바꾸기만 해도 실외 DQN 20.3% → 55.7%, 귀환 DQN 0.7% → 5.3%.
"""
import numpy as np
import torch as th
from torch.distributions import Categorical
from torch.nn import functional as F
from stable_baselines3 import DQN
from stable_baselines3.common.policies import ActorCriticCnnPolicy
from stable_baselines3.dqn.policies import CnnPolicy, QNetwork

from envs.cqb_env import CH_RETURNING


def home_blocked(obs, n_actions):
    """obs: (배치, 채널, H, W) 자기 중심 관측. 반환 (배치, 행동 수) bool: True = 가림.
    출발점 행동은 맨 마지막 번호(cqb_env.py 행동 번호 규칙). 귀환 단계가 아니면 그 행동만 가림."""
    obs = th.as_tensor(obs)
    _, _, h, w = obs.shape
    returning = obs[:, CH_RETURNING, h // 2, w // 2] > 0
    mask = th.zeros((obs.shape[0], n_actions), dtype=th.bool, device=obs.device)
    mask[:, n_actions - 1] = ~returning
    return mask


# ---------------------------------------------------------------- DQN
class HomeMaskQNetwork(QNetwork):
    def _predict(self, observation, deterministic: bool = True):
        q = self(observation)
        return q.masked_fill(home_blocked(observation, q.shape[1]), -th.inf).argmax(dim=1).reshape(-1)


class HomeMaskCnnPolicy(CnnPolicy):
    def make_q_net(self):
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return HomeMaskQNetwork(**net_args).to(self.device)


class HomeMaskDQN(DQN):
    """출발점 행동 가리기 DQN. boltzmann=True면 탐험을 점수 비례 확률로(온도 temp_start → temp_end)."""
    boltzmann = False
    temp_start, temp_end = 1.0, 0.1

    def temperature(self):
        frac = min(self.num_timesteps / max(self._total_timesteps * self.exploration_fraction, 1), 1.0)
        return self.temp_start + (self.temp_end - self.temp_start) * frac

    def _explore_actions(self, obs):
        obs = np.asarray(obs)
        n = int(self.action_space.n)
        mask = home_blocked(obs, n).cpu().numpy()
        if self.num_timesteps < self.learning_starts or not self.boltzmann:
            # 학습 시작 전(경험 모으기) 또는 기존 ε 탐험: 가리지 않은 행동 중 고르게
            return np.array([np.random.choice(np.flatnonzero(~m)) for m in mask])
        with th.no_grad():
            q = self.q_net(self.policy.obs_to_tensor(obs)[0]).cpu().numpy()
        z = np.where(mask, -np.inf, q / self.temperature())
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        return np.array([np.random.choice(n, p=pi) for pi in p])

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        # SB3 DQN 수집 단계: 학습 시작 전에는 무작위, 이후 predict(탐험 포함). 여기서 둘 다 가림 적용
        if self.boltzmann or self.num_timesteps < learning_starts:
            action = self._explore_actions(self._last_obs)
        else:
            action, _ = self.predict(self._last_obs, deterministic=False)
        return action, action

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        if not deterministic and not self.boltzmann and np.random.rand() < self.exploration_rate:
            obs = np.asarray(observation)
            batched = self.policy.is_vectorized_observation(obs)
            acts = self._explore_actions(obs if batched else obs[None])
            return (acts if batched else acts[0]), state
        return self.policy.predict(observation, state, episode_start, deterministic)

    def _on_step(self):
        super()._on_step()
        if self.boltzmann:
            self.logger.record("rollout/temperature", self.temperature())

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        """SB3 DQN.train()(2.9.2)과 같고, 다음 상태 최댓값에서 가린 행동만 뺌 (표시한 부분)."""
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma

            with th.no_grad():
                # ↓ 바뀐 부분
                blocked = home_blocked(replay_data.next_observations, int(self.action_space.n))
                next_q_values = self.q_net_target(replay_data.next_observations)
                next_q_values = next_q_values.masked_fill(blocked, -th.inf).max(dim=1, keepdim=True)[0]
                # ↑
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values

            current_q_values = th.gather(self.q_net(replay_data.observations), dim=1,
                                         index=replay_data.actions.long())
            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))


class BoltzmannHomeDQN(HomeMaskDQN):
    boltzmann = True


# ---------------------------------------------------------------- PPO
class HomeMaskPPOPolicy(ActorCriticCnnPolicy):
    """행동 분포를 만들 때마다 관측으로 가림을 계산해 그 행동의 점수(logit)를 매우 작게 둠.
    신경망 구조·파라미터는 기존 CnnPolicy와 같아서 기존 PPO 모델을 그대로 불러와 이어 학습할 수 있음."""
    _cur_mask = None

    def _with_mask(self, obs, fn, *args):
        self._cur_mask = home_blocked(obs, int(self.action_space.n))
        try:
            return fn(obs, *args)
        finally:
            self._cur_mask = None

    def forward(self, obs, deterministic=False):
        return self._with_mask(obs, super().forward, deterministic)

    def evaluate_actions(self, obs, actions):
        return self._with_mask(obs, super().evaluate_actions, actions)

    def get_distribution(self, obs):
        return self._with_mask(obs, super().get_distribution)

    def _get_action_dist_from_latent(self, latent_pi):
        dist = super()._get_action_dist_from_latent(latent_pi)
        if self._cur_mask is not None:
            dist.distribution = Categorical(logits=dist.distribution.logits.masked_fill(self._cur_mask, -1e8))
        return dist
