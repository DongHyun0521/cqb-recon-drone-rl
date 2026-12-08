"""벽 행동 가리기(dqn_extras.py 3번) 확인 (Claude 작성, 2026-11-24)
1) 끈 상태: 수정 전 train.py(백업 1124b)와 같은 클래스·같은 초기 신경망 (기본 / 분리+이중 두 설정)
2) 가리기 정확도: 무작위로 움직이며 매 스텝 '관측으로 만든 가리기'와 '실제로 부딪히는지'를 비교
   - 가린 행동은 반드시 부딪히는 행동이어야 함 (안전하게 갈 수 있는 길을 막으면 안 됨)
   - 실제 벽 충돌 중 몇 %를 미리 잡는지
3) 최선 행동·탐험 무작위 행동이 가린 행동을 고르지 않는지
4) 목표값 = 가린 행동을 뺀 다음 상태 최댓값 (직접 계산과 비교, 이중 포함)
5) 저장 → DQN.load로 불러도 가리기가 유지되는지 (평가 스크립트는 DQN.load를 씀)
6) 짧은 실제 학습 속도
사용: python 실험결과/check_wall_mask.py   (cqb_drone 폴더에서 실행)"""
import importlib.util, json, os, sys, time
sys.path.insert(0, os.getcwd())
import numpy as np
import torch as th
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
import dqn_extras
from dqn_extras import blocked_actions
from envs import CQBEnv
from envs.cqb_env import ACTIONS, PASSABLE
import train as new_train

spec = importlib.util.spec_from_file_location("train_old", "실험결과/train_backup_1124b.py")
old_train = importlib.util.module_from_spec(spec); spec.loader.exec_module(old_train)
kw = json.load(open("models/dqn_random20_r2_cnn_ego_fashmn3_s0/env_kwargs.json", encoding="utf-8"))
kw["map_name"] = "random20_r2"
env = make_vec_env(CQBEnv, n_envs=1, seed=0, env_kwargs=kw)
common = dict(seed=0, logdir=None, device="cpu", dqn_lr=5e-5, dqn_target_update=10000, dqn_n_steps=3)

# 1) 끈 상태
for extra in ({}, dict(dqn_dueling=1, dqn_double=1)):
    a = old_train.build_model("dqn", "cnn", env, **common, **extra)
    b = new_train.build_model("dqn", "cnn", env, **common, **extra)
    sa, sb = a.policy.state_dict(), b.policy.state_dict()
    same = type(a) is type(b) and type(a.policy) is type(b.policy) and sa.keys() == sb.keys() \
        and all(th.equal(sa[k], sb[k]) for k in sa)
    print(f"1) 끈 상태 {extra or '기본'}: {type(b).__name__}/{type(b.policy).__name__}, 초기 신경망 동일 {same}")

# 2) 가리기 정확도
e = CQBEnv(**kw); rng = np.random.default_rng(0)
masked = wrong = hits = caught = steps = 0
for ep in range(30):
    o, _ = e.reset(seed=900 + ep); done = False
    while not done:
        m = blocked_actions(o[None], e.action_space.n)[0].numpy()
        for act, (dx, dy) in ACTIONS.items():
            nx, ny = e.agent[0] + dx, e.agent[1] + dy
            collide = not e._in_bounds(nx, ny) or e.grid[ny, nx] not in PASSABLE
            masked += m[act]; wrong += m[act] and not collide
            hits += collide; caught += m[act] and collide
        o, _, te, tr, _ = e.step(int(rng.integers(e.action_space.n))); done = te or tr; steps += 1
print(f"2) {steps}스텝 × 이동 4방향: 가린 행동 {masked}개 중 실제로 안 부딪히는 행동 {wrong}개 (0이어야 함)"
      f" | 실제 벽·문·맵 끝 충돌 {hits}개 중 미리 잡은 비율 {caught / max(hits, 1):.1%}")

# 3) 행동 고르기
d = new_train.build_model("dqn", "cnn", env, **common, dqn_mask_walls=1)
dd = new_train.build_model("dqn", "cnn", env, **common, dqn_mask_walls=1, dqn_dueling=1, dqn_double=1)
print(f"3) 클래스 {type(d).__name__}/{type(d.policy).__name__}, {type(dd).__name__}/{type(dd.policy).__name__}")
obs = []; o, _ = e.reset(seed=1)
for t in range(400):
    obs.append(o); o, _, te, tr, _ = e.step(int(rng.integers(e.action_space.n)))
    if te or tr:
        o, _ = e.reset(seed=2 + t)
obs = np.stack(obs); mask = blocked_actions(obs, 5).numpy()
for name, model in (("가리기", d), ("가리기+분리+이중", dd)):
    greedy = model.predict(obs, deterministic=True)[0]
    model.exploration_rate = 1.0
    rand = np.concatenate([model.predict(obs, deterministic=False)[0] for _ in range(5)])
    with th.no_grad():
        raw = model.q_net(model.policy.obs_to_tensor(obs)[0]).argmax(1).numpy()
    print(f"   {name}: 최선 행동이 가린 행동 {int(mask[np.arange(len(obs)), greedy].sum())}/{len(obs)}"
          f" (가리기 전 Q 최댓값이었으면 {int(mask[np.arange(len(obs)), raw].sum())})"
          f" | 탐험 무작위 행동이 가린 행동 {int(np.tile(mask, (5, 1))[np.arange(len(rand)), rand].sum())}/{len(rand)}"
          f" | 탐험 행동 종류 {np.bincount(rand, minlength=5)}")

# 4) 목표값
for name, model in (("가리기", d), ("가리기+분리+이중", dd)):
    model.learning_starts = 10**9; model.learn(600)
    with th.no_grad():
        for p in model.q_net_target.parameters():
            p.add_(th.randn_like(p) * 0.05)
    batch = model.replay_buffer.sample(64); model.replay_buffer.sample = lambda *a_, **k_: batch
    with th.no_grad():
        blk = blocked_actions(batch.next_observations, 5)
        tg = model.q_net_target(batch.next_observations)
        if model.use_double:
            on = model.q_net(batch.next_observations).masked_fill(blk, -th.inf)
            nq = th.gather(tg, 1, on.argmax(1, keepdim=True))
        else:
            nq = tg.masked_fill(blk, -th.inf).max(1, keepdim=True)[0]
        disc = batch.discounts if batch.discounts is not None else model.gamma
        want = batch.rewards + (1 - batch.dones) * disc * nq
        plain = batch.rewards + (1 - batch.dones) * disc * tg.max(1, keepdim=True)[0]
    got = {}; orig = dqn_extras.F.smooth_l1_loss
    dqn_extras.F.smooth_l1_loss = lambda inp, tgt: (got.setdefault("t", tgt.clone()), orig(inp, tgt))[1]
    model.train(gradient_steps=1, batch_size=64); dqn_extras.F.smooth_l1_loss = orig
    print(f"4) {name}: 목표값 = 직접 계산 {th.allclose(got['t'], want)} | 다음 상태에 가린 행동 있는 표본 {int(blk.any(1).sum())}/64"
          f" | 가리기 없는 최댓값과 다른 표본 {int((~th.isclose(want, plain)).sum())}/64")

# 5) 저장 → 불러오기
path = os.path.join(os.environ.get("TMP_DIR", "."), "_mask_test")
d.save(path); loaded = DQN.load(path, device="cpu")
g1, g2 = d.predict(obs, deterministic=True)[0], loaded.predict(obs, deterministic=True)[0]
print(f"5) DQN.load: 정책 {type(loaded.policy).__name__}, 최선 행동 같음 {np.array_equal(g1, g2)},"
      f" 가린 행동 고름 {int(mask[np.arange(len(obs)), g2].sum())}")
os.remove(path + ".zip")

# 6) 속도
for name, extra in (("기존", {}), ("가리기", dict(dqn_mask_walls=1))):
    m = new_train.build_model("dqn", "cnn", env, **dict(common, device="cuda"), **extra)
    m.learning_starts = 500; t0 = time.time(); m.learn(3000)
    print(f"6) {name}: 3,000스텝 {time.time() - t0:.1f}초, 갱신 {m._n_updates}회")
