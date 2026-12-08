"""noise_aim 추가 검증: 기본값(꺼짐)에서 백업본과 행동·보상·관측이 완전히 같은지"""
import sys, os, importlib.util
sys.path.insert(0, os.getcwd())
import numpy as np
from envs.cqb_env import CQBEnv as New
spec = importlib.util.spec_from_file_location("old_env", sys.argv[1]); mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod); Old = mod.CQBEnv
cfgs = [dict(map_name="random10_dyn", sensor_radius=3, noise_detect=1, block_corners=1, max_steps=200),
        dict(map_name="random20_dyn", obs_mode="ego", sensor_radius=3, noise_detect=1, block_corners=1, obs_uint8=1, shot_delay=1, max_steps=600),
        dict(map_name="random20_ret", obs_mode="ego", sensor_radius=3, noise_detect=1, block_corners=1, obs_uint8=1, shot_delay=1, max_steps=800,
             target_relative=1, target_explore=0.95, shot_remaining_penalty=1, start_outside=1)]
for kw in cfgs:
    ok = True
    for ep in range(15):
        a, b = Old(**kw), New(**kw); oa, _ = a.reset(seed=ep); ob, _ = b.reset(seed=ep); rng = np.random.default_rng(ep)
        ok &= np.array_equal(oa, ob); done = False
        while not done:
            act = int(rng.integers(4)); ra = a.step(act); rb = b.step(act)
            ok &= np.array_equal(ra[0], rb[0]) and ra[1:4] == rb[1:4]; done = ra[2] or ra[3]
    print(kw["map_name"], "동일" if ok else "차이 있음!")
