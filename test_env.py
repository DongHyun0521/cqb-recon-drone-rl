"""환경 검증: Gymnasium 규격 검사, 맵 상태 출력, 무작위 맵 생성 통계, 무작위 에이전트 성능.

사용 예)
    python test_env.py                 # 고정 맵(basic10) + 무작위 맵(random10) 모두 검사
    python test_env.py --samples 5     # 생성된 무작위 맵 5개 출력
"""

import argparse
from collections import Counter

import numpy as np
from gymnasium.utils.env_checker import check_env

from envs import CQBEnv
from envs.maps import DOOR_OPEN, GAP


def run_random(env, episodes=300):
    rng = np.random.default_rng(0)
    results = []
    for ep in range(episodes):
        env.reset(seed=ep)
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(rng.integers(4))
            done = terminated or truncated
        results.append((env.episode_reward, info["explore_ratio"], info["success"], info["shot_down"], truncated))
    arr = np.array(results, dtype=float)
    print(f"  [무작위 에이전트 {episodes}회] 평균 보상 {arr[:, 0].mean():.2f} | 평균 탐색률 {arr[:, 1].mean():.1%} | "
          f"성공 {arr[:, 2].mean():.1%} | 격추 {arr[:, 3].mean():.1%} | 시간초과 {arr[:, 4].mean():.1%}")


def generation_stats(env, n=500):
    tries, layouts, door_watched, gap_watched = [], set(), 0, 0
    kinds, n_enemies = Counter(), Counter()
    for seed in range(n):
        env.reset(seed=seed)
        tries.append(env.generation_tries)
        layouts.add(env.layout)
        cover = env._coverage()
        door_watched += any(env.grid[y, x] == DOOR_OPEN for x, y in env.danger)
        gap_watched += any(env.grid[y, x] == GAP for x, y in cover)
        kinds.update(e.kind for e in env.enemies)
        n_enemies[len(env.enemies)] += 1
    tries = np.array(tries)
    print(f"  [맵 생성 {n}회] 서로 다른 건물 구조 {len(layouts)}개 | "
          f"채택까지 평균 생성 횟수 {tries.mean():.2f} (최대 {tries.max()}) | 검사 통과율 {n / tries.sum():.1%}")
    print(f"  [적 배치] 열린 문을 감시하는 맵 {door_watched / n:.1%} | 우회 틈을 감시하는 맵 {gap_watched / n:.1%}")
    if len(kinds) > 1:
        print(f"  [적 종류] {dict(kinds)} | 적 수별 맵 {dict(sorted(n_enemies.items()))}")


def _danger_rows(env):
    """적/감시 구역/순찰 경로/시작 위치를 표시한 레이아웃 (오른쪽에 나란히 출력용)."""
    rows = []
    for y, row in enumerate(env.layout):
        line = ""
        for x, ch in enumerate(row):
            if (x, y) == env.start_pos:
                line += "S"
            elif (x, y) in env.enemy_pos:
                line += "H"
            elif (x, y) in env.path_cells:
                line += "~"
            elif (x, y) in env.danger:
                line += "!"
            else:
                line += ch
        rows.append(line)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=3, help="출력할 무작위 맵 개수")
    parser.add_argument("--maps", default="basic10,random10,random10_dyn", help="검사할 맵 (쉼표로 구분)")
    parser.add_argument("--noise", action="store_true", help="근접 발각 규칙 켜기")
    args = parser.parse_args()

    for map_name in args.maps.split(","):
        print(f"===== {map_name} =====")
        env = CQBEnv(map_name=map_name, render_mode="ansi", noise_detect=args.noise)
        check_env(env, skip_render_check=True)
        print("  check_env 통과")
        obs, _ = env.reset(seed=0)
        print(f"  관측 shape {obs.shape} | 탐색 대상 칸 {env.n_explorable} | "
              f"안전하게 도달 가능한 최대 탐색률 {env.max_safe_explore():.1%} (목표 {env.target_explore:.0%})")

        if env.fixed_spec is None:
            generation_stats(env)
            for seed in range(args.samples):
                env.reset(seed=seed)
                enemies = ", ".join(f"{e.kind} {e.pos} {e.facing}" for e in env.enemies)
                print(f"\n  - 예시 맵 seed={seed} (시작 {env.start_pos}, 적: {enemies}, "
                      f"최대 탐색률 {env.max_safe_explore():.0%})")
                for row_layout, row_danger in zip(env.layout, _danger_rows(env)):
                    print(f"    {row_layout}    {row_danger}")
            print()
        run_random(CQBEnv(map_name=map_name, noise_detect=args.noise))

