"""1) 새 행동을 끈 상태가 수정 전(백업)과 완전히 같은지, 2) 조심 이동·대기 행동이 의도대로 동작하는지 확인."""
import importlib.util, json, os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
from envs import CQBEnv
from envs.cqb_env import ACTIONS
spec = importlib.util.spec_from_file_location("envs._old", sys.argv[1]); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
base = json.load(open("models/ppo_random20_r2_cnn_ego_fashm_s0/env_kwargs.json", encoding="utf-8"))
cfgs = [dict(), dict(frontier_action=1), dict(frontier_action=1, safety_shield=1), dict(frontier_action=1, safety_shield=1, enemy_memory=20),
        dict(frontier_action=1, safety_shield=2, enemy_memory=20, smart_escape=1)]
for extra in cfgs:
    kw = {k: v for k, v in base.items() if k not in ("frontier_action", "safety_shield", "enemy_memory")}; kw.update(extra)
    a, b = CQBEnv(**kw), old.CQBEnv(**kw); same = True; steps = 0
    assert a.action_space.n == b.action_space.n
    for ep in range(15):
        oa, _ = a.reset(seed=500 + ep); ob, _ = b.reset(seed=500 + ep); rng = np.random.default_rng(ep); done = False
        same &= np.array_equal(oa, ob)
        while not done:
            act = int(rng.integers(a.action_space.n))
            oa, ra, ta, tra, ia = a.step(act); ob, rb, tb, trb, ib = b.step(act); steps += 1
            same &= np.array_equal(oa, ob) and ra == rb and ta == tb and tra == trb
            done = ta or tra
    print(f"끈 상태 {extra}: {'동일' if same else '다름!'} ({steps}스텝)")
kw = dict(base); kw.update(cautious_action=1, wait_action=1)
e = CQBEnv(**kw); print("행동 수", e.action_space.n, "| 경계", e.act_frontier, "조심", e.act_cautious, "대기", e.act_wait)
bad = waits_ok = n_c = n_w = n_c_stop = 0
for ep in range(30):
    e.reset(seed=900 + ep); rng = np.random.default_rng(ep); done = False
    while not done:
        act = int(rng.choice([e.act_frontier, e.act_cautious, e.act_wait, 0, 1, 2, 3], p=[.4, .3, .1, .05, .05, .05, .05]))
        before = e.agent
        if act == e.act_cautious:
            pred = e._unsafe_cells(predict=True); step = e._frontier_step_with(pred)
            tgt = e._move_result(*step); n_c += 1; n_c_stop += step == (0, 0)
            bad += tgt in pred and step != (0, 0)
        _, _, te, tr, info = e.step(act); done = te or tr
        if act == e.act_wait:
            n_w += 1; waits_ok += e.agent == before or info["shield_uses"] > 0
print(f"조심 이동 {n_c}번: 예측 위험 칸으로 간 횟수 {bad}, 길 없어 제자리 {n_c_stop} | 대기 {n_w}번 중 제자리(또는 방패가 피함) {waits_ok}")
print("info:", {k: info[k] for k in ("frontier_moves", "cautious_moves", "wait_moves", "shield_uses")})
