"""DQN 개선(dqn_extras.py) 확인 (Claude 작성, 2026-11-24)
1) 둘 다 끈 상태: 수정 전 train.py(백업)와 같은 클래스·같은 초기 신경망
2) 분리 구조: Q = V + A - 평균A 가 맞는지, 저장 후 DQN.load로 다시 불러도 같은 Q인지
3) 이중 DQN: 목표값이 '현재 신경망이 고른 행동의 목표 신경망 값'인지 (직접 계산과 비교), 기존 DQN과 다른지
4) 짧은 실제 학습 속도 비교 (기존 / 분리+이중)
사용: python 실험결과/check_dqn_extras.py   (cqb_drone 폴더에서 실행)"""
import importlib.util, json, os, sys, time
sys.path.insert(0, os.getcwd())
import numpy as np
import torch as th
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
import dqn_extras
from envs import CQBEnv
import train as new_train

spec = importlib.util.spec_from_file_location("train_old", "실험결과/train_backup_1124.py")
old_train = importlib.util.module_from_spec(spec); spec.loader.exec_module(old_train)
kw = json.load(open("models/dqn_random20_r2_cnn_ego_fashmn3_s0/env_kwargs.json", encoding="utf-8"))
kw["map_name"] = "random20_r2"
env = make_vec_env(CQBEnv, n_envs=1, seed=0, env_kwargs=kw)
common = dict(seed=0, logdir=None, device="cpu", dqn_lr=5e-5, dqn_target_update=10000, dqn_n_steps=3)

# 1) 끈 상태
a = old_train.build_model("dqn", "cnn", env, **common)
b = new_train.build_model("dqn", "cnn", env, **common)
sa, sb = a.policy.state_dict(), b.policy.state_dict()
same = type(a) is type(b) is DQN and type(a.policy) is type(b.policy) and sa.keys() == sb.keys() \
    and all(th.equal(sa[k], sb[k]) for k in sa)
print(f"1) 끈 상태: 클래스 {type(b).__name__}/{type(b.policy).__name__}, 초기 신경망 {len(sa)}개 텐서 동일: {same}")

# 2) 분리 구조
d = new_train.build_model("dqn", "cnn", env, **common, dqn_dueling=1, dqn_double=1)
print(f"2) 클래스 {type(d).__name__}/{type(d.policy).__name__} | 목표망도 분리: {type(d.q_net_target.q_net).__name__}"
      f" | 변수 수 기존 {sum(p.numel() for p in b.policy.q_net.parameters()):,} → {sum(p.numel() for p in d.policy.q_net.parameters()):,}")
e = CQBEnv(**kw); obs = np.stack([e.reset(seed=s)[0] for s in range(8)])
with th.no_grad():
    t = d.policy.obs_to_tensor(obs)[0]; f = d.q_net.extract_features(t, d.q_net.features_extractor)
    head = d.q_net.q_net; v, adv = head.value(f), head.advantage(f); q = d.q_net(t)
print(f"   Q = V + A - 평균A: {th.allclose(q, v + adv - adv.mean(1, keepdim=True))} | 행동 평균 (Q - V) 최대 {(q - v).mean(1).abs().max():.1e}")
path = os.path.join(os.environ.get("TMP_DIR", "."), "_dueling_test")
d.save(path); loaded = DQN.load(path, device="cpu")
with th.no_grad():
    same_q = th.allclose(loaded.q_net(loaded.policy.obs_to_tensor(obs)[0]), q)
print(f"   저장 → DQN.load: 정책 {type(loaded.policy).__name__}, Q 같음 {same_q}")
os.remove(path + ".zip")

# 3) 이중 DQN 목표값
d.learning_starts = 10**9; d.learn(600)            # 경험만 모음 (갱신 없음)
with th.no_grad():                                   # 목표 신경망을 현재 신경망과 다르게 만들어 차이가 드러나게
    for p in d.q_net_target.parameters():
        p.add_(th.randn_like(p) * 0.05)
batch = d.replay_buffer.sample(64); d.replay_buffer.sample = lambda *a_, **k_: batch
with th.no_grad():
    nq_on, nq_tg = d.q_net(batch.next_observations), d.q_net_target(batch.next_observations)
    disc = batch.discounts if batch.discounts is not None else d.gamma
    want = batch.rewards + (1 - batch.dones) * disc * th.gather(nq_tg, 1, nq_on.argmax(1, keepdim=True))
    plain = batch.rewards + (1 - batch.dones) * disc * nq_tg.max(1, keepdim=True)[0]
got = {}
orig = dqn_extras.F.smooth_l1_loss
dqn_extras.F.smooth_l1_loss = lambda inp, tgt: (got.setdefault("t", tgt.clone()), orig(inp, tgt))[1]
d.train(gradient_steps=1, batch_size=64); dqn_extras.F.smooth_l1_loss = orig
print(f"3) 이중 DQN 목표값 = 직접 계산: {th.allclose(got['t'], want)} | 기존 방식과 다른 표본 {int((~th.isclose(want, plain)).sum())}/64"
      f" | 평균 목표값 이중 {want.mean():.3f} vs 기존 {plain.mean():.3f} | 갱신 횟수 {d._n_updates}")

# 4) 속도 (실제 학습 3,000스텝, GPU)
for name, extra in (("기존", {}), ("분리+이중", dict(dqn_dueling=1, dqn_double=1))):
    m = new_train.build_model("dqn", "cnn", env, **dict(common, device="cuda"), **extra)
    m.learning_starts = 500; t0 = time.time(); m.learn(3000)
    print(f"4) {name}: 3,000스텝 {time.time() - t0:.1f}초, 갱신 {m._n_updates}회")
