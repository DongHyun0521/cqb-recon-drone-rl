"""학습 단계의 첫 체크포인트에서 신경망 갱신이 실제로 일어나는지 확인 (2026-11-18 DQN 갱신 0회 사고 재발 방지)
사용: python check_updates.py <ppo|dqn> <체크포인트> <시작 모델 또는 -> <이어학습 1|0> <단계 시작 표시 파일>
실패(갱신이 예상의 절반 미만)면 종료 코드 1"""
import os
import sys

sys.path.insert(0, os.getcwd())
from stable_baselines3 import DQN, PPO  # noqa: E402

algo, ck, init, resume, start_mark = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1", sys.argv[5]
cls = PPO if algo == "ppo" else DQN
m = cls.load(ck, device="cpu")
if init != "-":
    m0 = cls.load(init, device="cpu")
    u0, t0 = m0._n_updates, (m0.num_timesteps if resume else 0)
else:
    u0, t0 = 0, 0
steps = m.num_timesteps - t0
du = m._n_updates - u0
# PPO: 8개 환경 × 256스텝 = 2,048스텝마다 10번 / DQN: 학습 시작(5,000스텝) 뒤 4스텝마다 1번
expected = steps / 2048 * 10 if algo == "ppo" else max(steps - 5_000, 0) / 4
ok = du > 0 and du >= 0.5 * expected
sec = os.path.getmtime(ck) - os.path.getmtime(start_mark)
extra = f" | 학습 시작 스텝 {m.learning_starts:,} | 탐험률 {m.exploration_rate:.3f}" if algo == "dqn" else ""
print(f"{ck}: {steps:,}스텝 | 갱신 +{du:,}회 (예상 약 {expected:,.0f}회){extra} | "
      f"속도 {steps / max(sec, 1):.0f}스텝/초 -> {'정상' if ok else '이상!'}", flush=True)
sys.exit(0 if ok else 1)
