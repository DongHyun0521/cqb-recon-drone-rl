"""최종 제출용 시연 화면 저장 (Claude 작성, 2026-12-04).
최종 모델(PPO fashmhr5 s0, DQN fashmhn3kbr5 s0)을 평가와 같은 방식(render_demo.py --mask-home)으로
평가 맵(시드 10000~)에서 돌려, 두 드론 모두 성공한 맵 / PPO만 성공한 맵을 찾아
주요 장면 PNG(드론 시점·전체 시점)와 GIF를 강화학습/제출자료/화면 폴더에 저장한다.
사용: python 실험결과/demo_capture.py   (cqb_drone 폴더에서)"""
import argparse
import os
import sys

sys.path.insert(0, os.getcwd())
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
from PIL import Image

from envs import CQBEnv
from envs.renderer import Renderer
from render_demo import load_policy

OUT = os.path.join("..", "제출자료", "화면")
os.makedirs(OUT, exist_ok=True)
MODELS = {
    "PPO": "models/ppo_random20_ret_r2_cnn_ego_fashmhr5_s0/final_model.zip",
    "DQN": "models/dqn_random20_ret_r2_cnn_ego_fashmhn3kbr5_s0/final_model.zip",
}


def make(name, seed):
    a = argparse.Namespace(random=False, model=MODELS[name], map=None, stochastic=True, mask_home=True, soft=1.0,
                           seed=seed)
    policy, _, kw = load_policy(a)
    env = CQBEnv(**kw)
    r = Renderer(env, mode="rgb_array", fps=8)
    r.title = f"{name} (최종 모델, 시드 0)"
    return env, policy, r


def run(name, seed, keep=False):
    """한 판 실행. keep=True면 매 스텝 (드론 시점, 전체 시점) 화면과 상태를 모아 반환."""
    env, policy, r = make(name, seed)
    obs, _ = env.reset(seed=seed)
    r.reset_episode(seed - 10_000 + 1)
    frames, done, info = [], False, {}

    def grab():
        r.fog = True
        fog = r.frame()
        r.fog = False
        full = r.frame()
        frames.append(dict(fog=fog, full=full, step=env.steps, returning=env.returning,
                           outside=getattr(env, "outside", None), explore=env.explore_ratio))

    if keep:
        grab()
    while not done:
        obs, _, te, tr, info = env.step(policy(obs))
        r.record_step(te, tr, info)
        done = te or tr
        if keep:
            grab()
    result = "success" if info.get("success") else ("shot_down" if info.get("shot_down") else "timeout")
    r.close()
    return result, env.steps, frames


def save(frames, prefix, picks):
    for label, idx in picks:
        f = frames[idx]
        Image.fromarray(f["fog"]).save(os.path.join(OUT, f"{prefix}_{label}_드론시점.png"))
        Image.fromarray(f["full"]).save(os.path.join(OUT, f"{prefix}_{label}_전체시점.png"))
    for view in ("full", "fog"):
        imgs = [Image.fromarray(f[view]).resize((f[view].shape[1] * 2 // 3, f[view].shape[0] * 2 // 3))
                for f in frames]
        imgs += [imgs[-1]] * 16
        imgs[0].save(os.path.join(OUT, f"{prefix}_{'전체' if view == 'full' else '드론'}시점.gif"), save_all=True,
                     append_images=imgs[1:], duration=125, loop=0, optimize=True)


def key_picks(frames):
    n = len(frames)
    ret = next((i for i, f in enumerate(frames) if f["returning"]), None)
    picks = [("1_출발", 0), ("2_탐색중", n // 3)]
    if ret is not None:
        picks += [("3_귀환시작", ret)]
    picks += [("4_끝", n - 1)]
    return picks


if __name__ == "__main__":
    both = ppo_only = None
    for seed in range(10_000, 10_100):
        rp, sp, _ = run("PPO", seed)
        if rp != "success":
            continue
        rd, sd, _ = run("DQN", seed)
        print(f"시드 {seed}: PPO {rp} {sp}스텝 / DQN {rd} {sd}스텝", flush=True)
        if rd == "success" and both is None and 150 <= sp <= 260:
            both = seed
        if rd != "success" and ppo_only is None:
            ppo_only = (seed, rd)
        if both and ppo_only:
            break
    print("둘 다 성공:", both, "/ PPO만 성공:", ppo_only)
    for name in ("PPO", "DQN"):
        res, steps, fr = run(name, both, keep=True)
        save(fr, f"A_같은맵_{name}", key_picks(fr))
        print(f"[같은 맵 {both}] {name}: {res} {steps}스텝 저장")
    seed, _ = ppo_only
    for name in ("PPO", "DQN"):
        res, steps, fr = run(name, seed, keep=True)
        save(fr, f"B_PPO만성공_{name}", [("끝", len(fr) - 1)])
        print(f"[맵 {seed}] {name}: {res} {steps}스텝 저장")
