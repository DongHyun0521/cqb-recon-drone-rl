"""예측 위험 채널(predict_obs) 확인 (Claude 작성):
1) 끈 상태가 수정 전(백업)과 완전히 같은지 (관측·보상·종료, 여러 설정)
2) 켠 상태: 채널이 1개 늘고, 기존 채널은 끈 상태와 같고, 새 채널은 _unsafe_cells(predict=True)와 같고, 진행(보상·종료)도 같은지
사용: python 실험결과/check_predict_obs.py <백업 cqb_env.py 경로>   (cqb_drone 폴더에서 실행)"""
import importlib.util, json, os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
from envs import CQBEnv
spec = importlib.util.spec_from_file_location("envs._old", sys.argv[1]); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
base = json.load(open("models/ppo_random20_r2_cnn_ego_fashmcw_s0/env_kwargs.json", encoding="utf-8"))
strip = ("frontier_action", "safety_shield", "enemy_memory", "cautious_action", "wait_action")
cfgs = [dict(), dict(frontier_action=1, safety_shield=1, enemy_memory=20),
        dict(frontier_action=1, safety_shield=1, enemy_memory=20, cautious_action=1, wait_action=1)]
for extra in cfgs:
    kw = {k: v for k, v in base.items() if k not in strip}; kw.update(extra)
    a, b = CQBEnv(**kw), old.CQBEnv(**kw); same = True; steps = 0
    same &= a.observation_space.shape == b.observation_space.shape and a.action_space.n == b.action_space.n
    for ep in range(15):
        oa, _ = a.reset(seed=500 + ep); ob, _ = b.reset(seed=500 + ep); rng = np.random.default_rng(ep); done = False
        same &= np.array_equal(oa, ob)
        while not done:
            act = int(rng.integers(a.action_space.n))
            oa, ra, ta, tra, _ = a.step(act); ob, rb, tb, trb, _ = b.step(act); steps += 1
            same &= np.array_equal(oa, ob) and ra == rb and ta == tb and tra == trb
            done = ta or tra
    print(f"끈 상태 {extra or '기본'}: {'동일' if same else '다름!'} ({steps}스텝)")

# 켠 상태 (PPO 실험 설정, 전체 시점으로도 확인)
for obs_mode in ("ego", "global"):
    kw = dict(base, obs_mode=obs_mode)
    off, on = CQBEnv(**kw), CQBEnv(**kw, predict_obs=1)
    ok_old = ok_new = ok_run = True; steps = ones = 0; ch = on.ch_predict
    print(f"[{obs_mode}] 채널 수: 끔 {off.observation_space.shape[0]} → 켬 {on.observation_space.shape[0]} (새 채널 번호 {ch})")
    for ep in range(15):
        o1, _ = off.reset(seed=700 + ep); o2, _ = on.reset(seed=700 + ep); rng = np.random.default_rng(ep); done = False
        while True:
            ok_old &= np.array_equal(o1, o2[:ch])
            # 새 채널을 전체 지도 좌표로 직접 만들어 비교
            raw = np.zeros((on.height, on.width), dtype=np.float32)
            for x, y in on._unsafe_cells(predict=True):
                if on._in_bounds(x, y):
                    raw[y, x] = 1.0
            full = np.zeros((on.n_channels, on.height, on.width), dtype=np.float32); full[ch] = raw
            exp = on._to_egocentric(full)[ch] if obs_mode == "ego" else raw
            ok_new &= np.array_equal(o2[ch], np.rint(exp * 255).astype(np.uint8))
            ones += int(raw.sum())
            if done:
                break
            act = int(rng.integers(on.action_space.n))
            o1, r1, t1, tr1, _ = off.step(act); o2, r2, t2, tr2, _ = on.step(act); steps += 1
            ok_run &= r1 == r2 and t1 == t2 and tr1 == tr2
            done = t1 or tr1
    print(f"[{obs_mode}] {steps}스텝 | 기존 채널 같음: {ok_old} | 새 채널 = 예측 위험 칸: {ok_new} | 보상·종료 같음: {ok_run} | 스텝당 예측 위험 칸 평균 {ones / max(steps, 1):.1f}")
