"""DQN 개선 두 가지 (Claude 작성, 2026-11-24). train.py의 --dqn-dueling, --dqn-double로 켬. 둘 다 끄면 기존 DQN과 완전히 같음.

1) 가치·이점 분리 구조 (Dueling network, Wang et al. 2016)
   Q(s,a) = V(s) + A(s,a) - 평균_a A(s,a)
   상태 자체의 가치 V와 '행동끼리의 차이' A를 따로 배움.
   배경: 기존 DQN은 Q값이 평균 약 17인데 1위·2위 행동 차이는 약 0.6에 불과해서(실험결과/qgap 진단),
   신경망 오차에 묻혀 행동 구분이 거의 안 됨 → 최선 행동이 사실상 무작위(직접 이동 비율 ≈ 4/5).
   분리 구조는 모든 행동이 공유하는 V를 한 번에 배우므로 작은 행동 차이를 더 잘 잡음.

2) 이중 DQN (Double DQN, van Hasselt et al. 2016)
   목표값 = r + γ · Q_목표망(s', argmax_a Q_현재망(s', a))
   다음 행동 '고르기'는 현재 신경망, 그 행동의 '값 매기기'는 목표 신경망으로 나눠
   max 연산 때문에 Q값이 실제보다 부풀려지는 문제(과대평가)를 줄임.
"""
import numpy as np
import torch as th
from torch import nn
from torch.nn import functional as F
from stable_baselines3 import DQN
from stable_baselines3.common.torch_layers import create_mlp
from stable_baselines3.dqn.policies import CnnPolicy, QNetwork


class DuelingHead(nn.Module):
    """특징(256) → 가치 V(1개) 갈래 + 이점 A(행동 수) 갈래 → Q. 갈래마다 기존과 같은 은닉층(net_arch=[256])."""

    def __init__(self, features_dim, action_dim, net_arch, activation_fn):
        super().__init__()
        self.value = nn.Sequential(*create_mlp(features_dim, 1, net_arch, activation_fn))
        self.advantage = nn.Sequential(*create_mlp(features_dim, action_dim, net_arch, activation_fn))

    def forward(self, features):
        adv = self.advantage(features)
        return self.value(features) + adv - adv.mean(dim=1, keepdim=True)


class DuelingQNetwork(QNetwork):
    """SB3 QNetwork에서 출력층(q_net)만 분리 구조로 바꿈. 특징 추출기(GridCNN)·행동 고르기(argmax)는 그대로."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.q_net = DuelingHead(self.features_dim, int(self.action_space.n), self.net_arch, self.activation_fn)


class DuelingCnnPolicy(CnnPolicy):
    """현재 신경망·목표 신경망 모두 분리 구조로 만듦."""

    def make_q_net(self):
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return DuelingQNetwork(**net_args).to(self.device)


class DoubleDQN(DQN):
    """SB3 DQN.train()(2.9.2)을 그대로 옮기고 목표값 계산 부분만 이중 DQN 방식으로 바꿈 (표시한 3줄)."""

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma

            with th.no_grad():
                # ↓ 바뀐 부분: 다음 행동은 현재 신경망이 고르고, 그 행동의 값은 목표 신경망으로 매김
                next_actions = self.q_net(replay_data.next_observations).argmax(dim=1, keepdim=True)
                next_q_values = th.gather(self.q_net_target(replay_data.next_observations), dim=1, index=next_actions)
                # ↑ (기존: 목표 신경망의 최댓값 next_q_values = q_net_target(...).max(dim=1))
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values

            current_q_values = self.q_net(replay_data.observations)
            current_q_values = th.gather(current_q_values, dim=1, index=replay_data.actions.long())

            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))


# ---------------------------------------------------------------------------------------------
# 3) 벽 행동 가리기 (행동 제거, Zahavy et al. 2018 'Learn What Not to Learn: Action Elimination with Deep RL')
#    (Claude 작성, 2026-11-24 오후) train.py --dqn-mask-walls 1로 켬.
#    배경(실험결과/greedy_diag_fashmn3.txt): 2번 DQN은 무작위 행동 0%일 때 30판 중 25~27판이 시간초과,
#    마지막 100스텝 동안 1.5칸에 머묾. 직접 이동의 절반이 '아는 벽에 부딪혀 제자리'(벽 충돌 4,439번 / 13,793스텝).
#    벽에 부딪히면 다음 관측이 거의 그대로라 같은 행동을 또 고르는 고리에 빠짐.
#    → 드론 자기 관측(자기 중심 지도)의 '알려진 벽·닫힌 문' 채널에서 바로 옆 칸이 막힌 이동 행동을 빼고 고름.
#      행동 고르기(최선 행동·탐험 무작위 행동)와 학습 목표값(다음 상태 최댓값) 모두에서 뺌.
#      관측에 이미 있는 정보만 쓰므로 드론이 모르는 걸 알려 주는 것은 아님. 환경·PPO는 그대로.
# ---------------------------------------------------------------------------------------------
from envs.cqb_env import ACTIONS, CH_DOOR_CLOSED, CH_WALL


def blocked_actions(obs, n_actions):
    """obs: (배치, 채널, H, W) 자기 중심 관측(드론이 정중앙). 반환: (배치, 행동 수) True = 아는 벽·닫힌 문으로 가는 이동.
    닫힌 문은 이 환경에서 열리지 않으므로 벽과 같음. 이동이 아닌 행동(경계 자동 등)은 가리지 않음."""
    obs = th.as_tensor(obs)
    b, _, h, w = obs.shape
    cy, cx = h // 2, w // 2
    wall = (obs[:, CH_WALL] > 0) | (obs[:, CH_DOOR_CLOSED] > 0)
    mask = th.zeros((b, n_actions), dtype=th.bool, device=obs.device)
    for a, (dx, dy) in ACTIONS.items():
        mask[:, a] = wall[:, cy + dy, cx + dx]
    return mask


class _MaskedPredict:
    """최선 행동을 고를 때 막힌 이동 행동의 Q값을 -무한대로 둠."""

    def _predict(self, observation, deterministic: bool = True):
        q = self(observation)
        q = q.masked_fill(blocked_actions(observation, q.shape[1]), -th.inf)
        return q.argmax(dim=1).reshape(-1)


class MaskedQNetwork(_MaskedPredict, QNetwork):
    pass


class MaskedDuelingQNetwork(_MaskedPredict, DuelingQNetwork):
    pass


class MaskedCnnPolicy(CnnPolicy):
    def make_q_net(self):
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return MaskedQNetwork(**net_args).to(self.device)


class MaskedDuelingCnnPolicy(CnnPolicy):
    def make_q_net(self):
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return MaskedDuelingQNetwork(**net_args).to(self.device)


class MaskedDQN(DQN):
    """벽 행동 가리기 DQN. use_double=True면 이중 DQN 목표값도 함께 (MaskedDoubleDQN)."""
    use_double = False

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        # 탐험 무작위 행동도 막힌 이동은 빼고 고름 (그 외는 SB3 DQN.predict와 같음)
        if not deterministic and np.random.rand() < self.exploration_rate:
            obs = np.asarray(observation)
            batched = self.policy.is_vectorized_observation(obs)
            mask = blocked_actions(obs if batched else obs[None], int(self.action_space.n)).cpu().numpy()
            acts = np.array([np.random.choice(np.flatnonzero(~m)) for m in mask])
            return (acts if batched else acts[0]), state
        return self.policy.predict(observation, state, episode_start, deterministic)

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma

            with th.no_grad():
                # ↓ 바뀐 부분: 다음 상태에서 막힌 이동 행동은 최댓값 후보에서 뺌
                blocked = blocked_actions(replay_data.next_observations, int(self.action_space.n))
                next_target = self.q_net_target(replay_data.next_observations)
                if self.use_double:
                    online = self.q_net(replay_data.next_observations).masked_fill(blocked, -th.inf)
                    next_q_values = th.gather(next_target, dim=1, index=online.argmax(dim=1, keepdim=True))
                else:
                    next_q_values = next_target.masked_fill(blocked, -th.inf).max(dim=1, keepdim=True)[0]
                # ↑
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values

            current_q_values = self.q_net(replay_data.observations)
            current_q_values = th.gather(current_q_values, dim=1, index=replay_data.actions.long())

            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))


class MaskedDoubleDQN(MaskedDQN):
    use_double = True
