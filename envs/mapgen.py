"""무작위 건물 생성기.

바깥 벽 안쪽 공간을 벽으로 재귀 분할(BSP)해서 방을 만들고, 각 분할 벽에 문(열림/닫힘)과
드론 전용 우회 틈을 무작위로 뚫는다. 적 1명은 주로 열린 문을 마주 보고 지키도록(치명적 깔때기) 배치한다.
드론 시작 위치는 환경(CQBEnv)이 적 감시 구역을 계산한 뒤 안전한 칸 중에서 고른다.
풀 수 있는 맵인지(목표 탐색률 도달 가능 여부)도 환경에서 검사하고, 불가능하면 다시 생성한다.
"""

from dataclasses import replace

from envs.maps import DIRECTIONS, Enemy, MapSpec

MIN_ROOM = 2  # 방의 최소 폭/높이(칸)


def generate_building(rng, size=10, max_depth=2, p_door_closed=0.3, p_gap=0.5, enemy_range=3,
                      p_watch_door=0.8, n_enemies=(1, 1), kinds=("static",), outdoor=False, p_window_open=0.5):
    """rng: numpy Generator. 문자 레이아웃(MapSpec)을 반환.
    n_enemies: (최소, 최대) 적 수, kinds: 무작위로 고를 적 종류 (envs/enemies.py).
    outdoor: 가장 바깥 1줄을 실외(,)로 두고, 건물 외벽에 정문 1개와 창문(열림 / 닫힘)을 뚫는다 (귀환 임무용).
    기본값(적 1명, 고정형, 실외 없음)일 때는 난수를 추가로 쓰지 않아 기존 맵과 똑같이 생성된다."""
    m = 1 if outdoor else 0   # 실외 테두리 두께
    grid = [["," if outdoor else "#"] * size for _ in range(size)]
    for y in range(m, size - m):
        for x in range(m, size - m):
            grid[y][x] = "#"
    for y in range(1 + m, size - 1 - m):
        for x in range(1 + m, size - 1 - m):
            grid[y][x] = "."

    def split(x0, y0, x1, y1, depth):
        w, h = x1 - x0 + 1, y1 - y0 + 1
        can_v = w >= 2 * MIN_ROOM + 1   # 세로 벽을 세울 수 있는가
        can_h = h >= 2 * MIN_ROOM + 1   # 가로 벽을 세울 수 있는가
        if depth == 0 or not (can_v or can_h):
            return
        if can_v and can_h:
            vertical = w > h if w != h else bool(rng.integers(2))
        else:
            vertical = can_v

        if vertical:
            wx = int(rng.integers(x0 + MIN_ROOM, x1 - MIN_ROOM + 1))
            cells = [(wx, y) for y in range(y0, y1 + 1)]
        else:
            wy = int(rng.integers(y0 + MIN_ROOM, y1 - MIN_ROOM + 1))
            cells = [(x, wy) for x in range(x0, x1 + 1)]
        for x, y in cells:
            grid[y][x] = "#"
        _punch_openings(grid, cells, rng, p_door_closed, p_gap)

        if vertical:
            split(x0, y0, wx - 1, y1, depth - 1)
            split(wx + 1, y0, x1, y1, depth - 1)
        else:
            split(x0, y0, x1, wy - 1, depth - 1)
            split(x0, wy + 1, x1, y1, depth - 1)

    split(1 + m, 1 + m, size - 2 - m, size - 2 - m, max_depth)
    if outdoor:
        _punch_exterior(grid, rng, size, p_window_open)

    lo, hi = n_enemies
    count = lo if lo == hi else int(rng.integers(lo, hi + 1))
    enemies, occupied = [], set()
    for _ in range(count):
        enemy = _place_enemy(grid, rng, enemy_range, p_watch_door)
        if len(kinds) > 1:
            enemy = _make_kind(enemy, kinds[int(rng.integers(len(kinds)))], grid, rng)
        cells = set(enemy.path) | {enemy.pos}
        if cells & occupied:          # 다른 적의 위치·순찰 경로와 겹치면 이 적은 생략
            continue
        occupied |= cells
        enemies.append(enemy)
    layout = tuple("".join(row) for row in grid)
    return MapSpec(layout=layout, enemies=tuple(enemies))


def _punch_exterior(grid, rng, size, p_window_open, n_windows=(2, 4)):
    """건물 외벽(실외 테두리 바로 안쪽)에 정문 1개와 건물 전체에 창문 n_windows개를 뚫는다.
    창문이 많으면 밖에서 들여다보기만 해도 내부 대부분이 보여 진입할 이유가 없어지므로, 창문 없는 방이 생기도록 적게 둔다.
    안쪽이 빈 칸이고 바깥이 실외인 외벽 칸만 후보 (방 사이 벽과 만나는 곳은 제외)."""
    lo, hi = 1, size - 2      # 외벽이 놓인 행/열
    sides = [
        [(x, lo) for x in range(lo + 1, hi) if grid[lo + 1][x] == "."],    # 위
        [(x, hi) for x in range(lo + 1, hi) if grid[hi - 1][x] == "."],    # 아래
        [(lo, y) for y in range(lo + 1, hi) if grid[y][lo + 1] == "."],    # 왼쪽
        [(hi, y) for y in range(lo + 1, hi) if grid[y][hi - 1] == "."],    # 오른쪽
    ]
    entrance_side = int(rng.integers(4))
    ex, ey = sides[entrance_side][int(rng.integers(len(sides[entrance_side])))]
    grid[ey][ex] = "O"                                  # 정문 (항상 열림)
    cells = [c for side in sides for c in side if grid[c[1]][c[0]] == "#"]
    n = min(len(cells), int(rng.integers(n_windows[0], n_windows[1] + 1)))
    for i in rng.choice(len(cells), size=n, replace=False):
        wx, wy = cells[int(i)]
        grid[wy][wx] = "W" if rng.random() < p_window_open else "X"


def _make_kind(enemy, kind, grid, rng):
    """고정형 적을 다른 종류로 바꾼다. 순찰 경로를 만들 수 없으면 회전 보초로 대신한다."""
    if kind == "static":
        return enemy
    if kind in ("patrol", "patrol_scan"):
        path = _patrol_path(grid, enemy.pos, rng)
        if len(path) >= 2:
            i = path.index(enemy.pos)
            nxt = path[i + 1] if i + 1 < len(path) else path[i - 1]
            facing = {v: k for k, v in DIRECTIONS.items()}[(nxt[0] - enemy.pos[0], nxt[1] - enemy.pos[1])]
            return replace(enemy, kind=kind, path=tuple(path), period=2, facing=facing)
    return replace(enemy, kind="rotate", period=int(rng.integers(3, 6)))


def _patrol_path(grid, pos, rng):
    """pos를 지나는 가로 또는 세로 직선 위의 빈 칸 3~5개 (문 · 틈 · 벽에서 멈춤)."""
    ax, ay = ((1, 0), (0, 1))[int(rng.integers(2))]
    target = int(rng.integers(3, 6))
    path = [pos]
    for sign in (1, -1):
        x, y = pos
        while len(path) < target:
            x, y = x + ax * sign, y + ay * sign
            if grid[y][x] != ".":
                break
            if sign == 1:
                path.append((x, y))
            else:
                path.insert(0, (x, y))
    return path


def _place_enemy(grid, rng, enemy_range, p_watch_door):
    """p_watch_door 확률로 '열린 문을 마주 보고 지키는 적'(치명적 깔때기)을, 아니면 무작위 위치·방향의 적을 배치.
    우회 틈이 감시 구역에 들어간 맵은 환경(CQBEnv)의 검사에서 탈락시킨다."""
    if rng.random() < p_watch_door:
        candidates = _door_watch_spots(grid, enemy_range)
        if candidates:
            pos, facing = candidates[int(rng.integers(len(candidates)))]
            return Enemy(pos=pos, facing=facing, view_range=enemy_range)

    size = len(grid)
    empties = [(x, y) for y in range(size) for x in range(size) if grid[y][x] == "."]
    ex, ey = empties[int(rng.integers(len(empties)))]
    # 벽을 바로 마주하지 않는 방향 중 무작위
    open_dirs = [d for d, (fx, fy) in DIRECTIONS.items() if grid[ey + fy][ex + fx] in ".OG"]
    facing = open_dirs[int(rng.integers(len(open_dirs)))] if open_dirs else "N"
    return Enemy(pos=(ex, ey), facing=facing, view_range=enemy_range)


def _door_watch_spots(grid, enemy_range):
    """열린 문에서 방 안쪽으로 2~enemy_range칸 떨어진(좌우 1칸 오차 허용) 빈 칸과, 그 자리에서 문을 바라보는 방향."""
    size = len(grid)
    name_of = {v: k for k, v in DIRECTIONS.items()}
    spots = []
    for dy in range(size):
        for dx in range(size):
            if grid[dy][dx] != "O":
                continue
            for fx, fy in DIRECTIONS.values():          # 문에서 방 안쪽으로 들어가는 방향
                if grid[dy + fy][dx + fx] != ".":
                    continue
                px, py = abs(fy), abs(fx)                # 그 방향에 수직인 방향
                for k in range(2, enemy_range + 1):
                    for side in (-1, 0, 1):
                        ex, ey = dx + fx * k + px * side, dy + fy * k + py * side
                        if 0 <= ex < size and 0 <= ey < size and grid[ey][ex] == ".":
                            spots.append(((ex, ey), name_of[(-fx, -fy)]))
    return spots


def _punch_openings(grid, cells, rng, p_door_closed, p_gap):
    """분할 벽 위에 문 1개(열림/닫힘)와 확률적으로 우회 틈 1개를 뚫는다.
    문/틈은 양쪽이 모두 빈 칸인 위치에만 둔다(벽끼리 만나는 모서리에 문이 생기지 않도록)."""
    candidates = [c for c in cells if _both_sides_open(grid, c)]
    if not candidates:
        return
    order = rng.permutation(len(candidates))
    dx, dy = candidates[order[0]]
    grid[dy][dx] = "C" if rng.random() < p_door_closed else "O"
    if len(candidates) > 1 and rng.random() < p_gap:
        gx, gy = candidates[order[1]]
        grid[gy][gx] = "G"


def _both_sides_open(grid, cell):
    x, y = cell
    horiz = grid[y][x - 1] == "." and grid[y][x + 1] == "."
    vert = grid[y - 1][x] == "." and grid[y + 1][x] == "."
    return horiz or vert
