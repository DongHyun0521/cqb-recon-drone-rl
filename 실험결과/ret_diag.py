"""확장 2번(창문 + 실외 출발 + 귀환) 평가 (Claude 작성, 2026-11-29).
모델 하나를 env_kwargs.json 설정으로 N판(시드 10000+판) 돌려 성공·격추·시간초과를 탐색 중/귀환 중으로 나누고,
탐색률, 성공 판 평균 스텝(그중 귀환 스텝), 귀환 단계에서 '출발점으로 한 걸음' 행동을 고른 비율을 출력.
사용: python 실험결과/ret_diag.py <모델 폴더> <ppo|dqn> <final_model|best_model|체크포인트> [판 수] [stoch|det|eps10|soft1]"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np
import torch
from stable_baselines3 import DQN, PPO

from envs import CQBEnv

folder, algo, ck = sys.argv[1], sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 100
mode = sys.argv[5] if len(sys.argv) > 5 else ("stoch" if algo == "ppo" else "eps10")
kw = json.load(open(os.path.join(folder, "env_kwargs.json"), encoding="utf-8"))
# (2026-12-01) 환경변수 EXTRA="키=값,..."로 환경 설정을 평가 때만 덮어씀(예: EXTRA=frontier_risk_cost=5). 없으면 기존과 같음
for item in filter(None, os.environ.get("EXTRA", "").split(",")):
    k_, v_ = item.split("=")
    kw[k_] = float(v_) if "." in v_ else int(v_)
# (2026-12-01) algo=rule: 학습 없는 규칙 드론(탐색 = 경계로 한 걸음, 귀환 = 출발점으로 한 걸음), 폴더는 설정만 씀
# (2026-12-02) algo=random: 무작위 드론(모든 행동 중 균등하게 무작위), 기준선용. RSEED로 무작위 시드 변경(기본 0 = 기존과 같음)
model = None if algo in ("rule", "random", "rulehide") else (PPO if algo == "ppo" else DQN).load(os.path.join(folder, ck), device="cpu")
env = CQBEnv(**kw)
rng = np.random.default_rng(int(os.environ.get("RSEED", 0)))


# 모드 끝에 m을 붙이면(예: soft1m, stochm, eps10m) 탐색 중에는 '출발점으로 한 걸음'을 고를 수 없게 막음(평가 때만, 2026-11-29)
mask = mode.endswith("m")
base = mode[:-1] if mask else mode
A = env.action_space.n


def allowed():
    ok = np.ones(A, dtype=bool)
    if mask and env.act_home is not None and not env.returning:
        ok[env.act_home] = False
    return ok


def act(obs):
    if algo == "rule":
        return env.act_home if env.returning else env.act_frontier
    if algo == "random":
        return int(rng.integers(A))
    if algo == "rulehide":  # (2026-12-02) 규칙 드론 + 숨기: 탐색 중 다음 경계 걸음이 예측 위험 칸이고 지금은 아니면 '숨기'
        if env.returning:
            return env.act_home
        step = env._frontier_step()
        risky = env._unsafe_cells(predict=True)
        if step != (0, 0) and env._move_result(*step) in risky and env.agent not in risky:
            return env.act_hide
        return env.act_frontier
    ok = allowed()
    if base == "eps10" and rng.random() < 0.1:
        return int(rng.choice(np.flatnonzero(ok)))
    if base.startswith("soft"):  # DQN 확률로 고르기 p ∝ exp(Q/T)
        T = float(base[4:])
        with torch.no_grad():
            q = model.policy.q_net(model.policy.obs_to_tensor(obs)[0])[0].cpu().numpy()
        p = np.where(ok, np.exp((q - q[ok].max()) / T), 0.0)
        return int(rng.choice(A, p=p / p.sum()))
    if not mask:  # 기존 평가와 똑같이
        return int(model.predict(obs, deterministic=(base == "det"))[0])
    if algo == "dqn":  # det / eps10의 나머지 90%: 허용된 행동 중 Q값 1등
        with torch.no_grad():
            q = model.policy.q_net(model.policy.obs_to_tensor(obs)[0])[0].cpu().numpy()
        return int(np.argmax(np.where(ok, q, -np.inf)))
    if not mask:
        return int(model.predict(obs, deterministic=(base == "det"))[0])
    with torch.no_grad():  # PPO: 행동 확률에서 막힌 행동을 빼고 다시 나눔
        p = model.policy.get_distribution(model.policy.obs_to_tensor(obs)[0]).distribution.probs[0].cpu().numpy()
    p = np.where(ok, p, 0.0)
    return int(np.argmax(p)) if base == "det" else int(rng.choice(A, p=p / p.sum()))


succ = shot_e = shot_r = to_e = to_r = 0
hide_n = act_n = 0  # (2026-12-02) '숨기' 행동을 고른 횟수 / 전체 행동 수
steps, ret_steps, explore, home_share = [], [], [], []
for ep in range(n):
    obs, _ = env.reset(seed=10_000 + ep)
    done, ret_at, ret_acts, ret_home = False, None, 0, 0
    while not done:
        a = act(obs)
        if env.returning:
            ret_at = env.steps if ret_at is None else ret_at
            ret_acts += 1
            ret_home += a == env.act_home
        hide_n += env.act_hide is not None and a == env.act_hide
        act_n += 1
        obs, _, te, tr, info = env.step(a)
        done = te or tr
    explore.append(info["explore_ratio"])
    if ret_acts:
        home_share.append(ret_home / ret_acts)
    if info["success"]:
        succ += 1
        steps.append(env.steps)
        ret_steps.append(env.steps - ret_at)
    elif info["shot_down"]:
        shot_r += ret_at is not None
        shot_e += ret_at is None
    else:
        to_r += ret_at is not None
        to_e += ret_at is None
reached = succ + shot_r + to_r
tag = {"rule": "규칙 드론", "rulehide": "규칙 드론+숨기","random": f"무작위 드론(RSEED {os.environ.get('RSEED', 0)})"}.get(algo, os.path.basename(folder))
extra = os.environ.get("EXTRA", "")
print(f"[{tag} {ck} {mode} {n}판{' ' + extra if extra else ''}] 성공 {succ / n:.0%} | "
      f"격추 {(shot_e + shot_r) / n:.0%} (탐색 중 {shot_e}, 귀환 중 {shot_r}) | "
      f"시간초과 {(to_e + to_r) / n:.0%} (탐색 중 {to_e}, 귀환 중 {to_r}) | 탐색률 {np.mean(explore):.1%}\n"
      f"   귀환 단계 도달 {reached}판 → 도착 {succ}판 ({succ / reached if reached else float('nan'):.0%}) | "
      f"성공 평균 {np.mean(steps) if steps else float('nan'):.0f}스텝 (그중 귀환 {np.mean(ret_steps) if ret_steps else float('nan'):.0f}스텝) | "
      f"귀환 중 '출발점으로 한 걸음' 선택 {np.mean(home_share) if home_share else float('nan'):.0%}"
      + (f" | '숨기' 선택 {hide_n / act_n:.1%}" if env.act_hide is not None else ""), flush=True)
