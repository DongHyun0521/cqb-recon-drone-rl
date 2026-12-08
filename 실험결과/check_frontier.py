"""프런티어 보상 검증
1) r_frontier=0(기본)이면 백업본과 관측·보상·종료가 완전히 같은지
2) r_frontier=0.1이면 '추가된 보상'(새 보상 - 옛 보상, 같은 행동·같은 시드)이 의도대로인지
3) 속도 차이"""
import sys, os, time, importlib.util
sys.path.insert(0, os.getcwd())
import numpy as np
from envs.cqb_env import CQBEnv as New
spec = importlib.util.spec_from_file_location("old_env", sys.argv[1]); mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod); Old = mod.CQBEnv

FINAL = dict(obs_mode="ego", sensor_radius=3, noise_detect=1, block_corners=1, obs_uint8=1, shot_delay=1, noise_aim=1,
             max_steps=800, target_relative=1, target_explore=0.95, min_safe_explore=0.9, shot_remaining_penalty=1)
cfgs = [dict(map_name="random10_dyn", sensor_radius=3, noise_detect=1, block_corners=1, max_steps=200),
        dict(map_name="random20_ret", obs_mode="ego", sensor_radius=3, noise_detect=1, block_corners=1, obs_uint8=1, shot_delay=1,
             max_steps=800, target_relative=1, target_explore=0.95, shot_remaining_penalty=1, start_outside=1),
        dict(FINAL, map_name="random10_r2", max_steps=300),
        dict(FINAL, map_name="random20_r2_e0"), dict(FINAL, map_name="random20_r2")]
print("[1] 꺼짐(기본값)일 때 백업본과 비교")
for kw in cfgs:
    ok = True
    for ep in range(10):
        a, b = Old(**kw), New(**kw); oa, _ = a.reset(seed=ep); ob, _ = b.reset(seed=ep); rng = np.random.default_rng(ep)
        ok &= np.array_equal(oa, ob); done = False
        while not done:
            act = int(rng.integers(4)); ra = a.step(act); rb = b.step(act)
            ok &= np.array_equal(ra[0], rb[0]) and ra[1:4] == rb[1:4]; done = ra[2] or ra[3]
    print(f"  {kw['map_name']:16s}", "동일" if ok else "차이 있음!")

print("[2] r_frontier=0.1 추가 보상 (무작위 행동 30판)")
for name in ("random20_r2_e0", "random20_r2"):
    kw = dict(FINAL, map_name=name)
    F, ep_sum, d0s, dT, same_obs = [], [], [], [], True
    for ep in range(30):
        a, b = Old(**kw), New(**kw, r_frontier=0.1); a.reset(seed=ep); b.reset(seed=ep); rng = np.random.default_rng(ep)
        d0s.append(b.frontier_dist); done = False; s = 0.0
        while not done:
            act = int(rng.integers(4)); ra = a.step(act); rb = b.step(act)
            same_obs &= np.array_equal(ra[0], rb[0]) and ra[2:4] == rb[2:4]
            f = rb[1] - ra[1]; F.append(f); s += f; done = ra[2] or ra[3]
        ep_sum.append(s); dT.append(b.frontier_dist)
    F = np.array(F)
    print(f"  {name}: 관측·종료 동일 {same_obs} | 시작 거리 평균 {np.mean(d0s):.1f} | 끝 거리 평균 {np.mean(dT):.1f}")
    print(f"    스텝당 추가 보상: 평균 {F.mean():+.4f} | +0.09 이상(다가감) {np.mean(F > 0.09):.0%} | "
          f"-0.09 이하(멀어짐) {np.mean(F < -0.09):.0%} | 거의 0(그대로) {np.mean(abs(F) < 0.02):.0%} | 최대 {F.max():+.2f} 최소 {F.min():+.2f}")
    print(f"    에피소드 합계 평균 {np.mean(ep_sum):+.2f} (참고: 같은 판 기존 보상 대비 작아야 함)")

print("[3] 속도 (random20_r2, 무작위 행동 3000스텝)")
for label, cls, extra in (("기존", Old, {}), ("프런티어", New, dict(r_frontier=0.1))):
    env = cls(**dict(FINAL, map_name="random20_r2"), **extra); env.reset(seed=0); rng = np.random.default_rng(0)
    t = time.perf_counter()
    for _ in range(3000):
        _, _, te, tr, _ = env.step(int(rng.integers(4)))
        if te or tr:
            env.reset()
    print(f"  {label}: {3000 / (time.perf_counter() - t):.0f} 스텝/초")
