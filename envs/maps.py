"""CQB 실내 맵 정의.

레이아웃 문자
    #  벽
    .  빈 통로
    O  열린 문 (Opened door: 드론 통과 가능, 시야 통과)
    C  닫힌 문 (Closed door: 통과 불가, 시야 차단)
    G  드론 전용 우회 틈 (Gap: 환풍구/잔해 틈, 통과 가능, 시야 통과)
    S  드론 시작 위치 (Start: 빈 통로로 취급)
    ,  건물 바깥 (실외: 통과 가능, 시야 통과, 탐색 대상 아님)
    W  열린 창문 (Window: 통과 가능, 시야 통과)
    X  닫힌 창문 (통과 불가, 시야 차단)

화면 출력 전용 문자 (레이아웃에는 쓰지 않음)
    D  드론 현재 위치 (Drone)
    H  적 (Hostile)
    !  적 감시 구역

좌표는 (x, y)이며 y가 아래로 증가한다.
"""

from dataclasses import dataclass, field

# 타일 코드
EMPTY = 0
WALL = 1
DOOR_OPEN = 2
DOOR_CLOSED = 3
GAP = 4
OUTSIDE = 5
WINDOW_OPEN = 6
WINDOW_CLOSED = 7

CHAR_TO_TILE = {
    ".": EMPTY,
    "S": EMPTY,
    "#": WALL,
    "O": DOOR_OPEN,
    "C": DOOR_CLOSED,
    "G": GAP,
    ",": OUTSIDE,
    "W": WINDOW_OPEN,
    "X": WINDOW_CLOSED,
}

# 적이 바라보는 방향 → (dx, dy)
DIRECTIONS = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}


@dataclass(frozen=True)
class Enemy:
    pos: tuple[int, int]
    facing: str  # "N" / "E" / "S" / "W"
    view_range: int = 4
    kind: str = "static"       # static / rotate / patrol / patrol_scan (envs/enemies.py)
    path: tuple = ()           # 순찰 경로 (patrol 계열)
    period: int = 1            # rotate: 회전 주기 / patrol 계열: 이동 주기 (스텝)


@dataclass(frozen=True)
class MapSpec:
    layout: tuple[str, ...]
    enemies: tuple[Enemy, ...] = field(default_factory=tuple)


# 10x10 기본 맵
#  - 아래쪽 복도(시작) → 왼쪽 위 방은 문(2,5)으로 연결
#  - 오른쪽 위 방은 왼쪽 방의 문(4,3) 또는 복도의 우회 틈(6,5)으로 진입
#  - 적은 (8,1)에서 서쪽(문 4,3 방향)을 감시 → 정문은 '치명적 깔때기', 틈으로 우회해야 안전
BASIC_10 = MapSpec(
    layout=(
        "##########",
        "#...#....#",
        "#...#....#",
        "#...O....#",
        "#...#....#",
        "##O###G###",
        "#........#",
        "#........#",
        "#S.......#",
        "##########",
    ),
    enemies=(Enemy(pos=(8, 1), facing="W", view_range=4),),
)

MAPS = {
    "basic10": BASIC_10,
}

# 매 에피소드 새 건물을 생성하는 맵 (envs/mapgen.py의 generate_building 인자)
RANDOM_MAPS = {
    "random10": dict(size=10, max_depth=2, enemy_range=3),
    # 동적 장애물: 적 1~2명, 고정 · 회전 · 순찰 · 수색형 중 무작위
    "random10_dyn": dict(size=10, max_depth=2, enemy_range=3, n_enemies=(1, 2),
                         kinds=("static", "rotate", "patrol", "patrol_scan")),
    # 20×20: 방 4~8개, 적 2~4명 (적이 더 많으면 풀 수 있는 맵이 거의 생성되지 않음)
    "random20_dyn": dict(size=20, max_depth=3, enemy_range=3, n_enemies=(2, 4),
                         kinds=("static", "rotate", "patrol", "patrol_scan")),
    # 귀환 임무용: 가장 바깥 1줄은 실외, 건물 외벽에 창문 · 정문. 실외에서 출발 → 내부 탐색 → 출발점 귀환
    "random12_ret": dict(size=12, max_depth=2, enemy_range=3, n_enemies=(1, 2), outdoor=True,
                         kinds=("static", "rotate", "patrol", "patrol_scan")),
    "random20_ret": dict(size=20, max_depth=3, enemy_range=3, n_enemies=(2, 4), outdoor=True,
                         kinds=("static", "rotate", "patrol", "patrol_scan")),
    # 적 수 커리큘럼 0단계 (적 없음): 진입 → 탐색 → 귀환만 먼저 익힘
    # (적이 있는 맵부터 시작하면 '건물에 안 들어가기'로 굳어 버림, 2026-11-16 long1 실험)
    "random20_ret_e0": dict(size=20, max_depth=3, enemy_range=3, n_enemies=(0, 0), outdoor=True),
    # 적 수 커리큘럼 1단계 (1~2명) → random20_ret (2~4명, 팀급) → 이후 30×30 분대급
    "random20_ret_e1": dict(size=20, max_depth=3, enemy_range=3, n_enemies=(1, 2), outdoor=True,
                            kinds=("static", "rotate", "patrol", "patrol_scan")),
    # 2026-11-18 최종 실험 세트: 실내 출발 · 창문/귀환 없음, 적 시야 2칸 (드론 센서 3칸이 적보다 1칸 멀리 봄)
    "random10_r2": dict(size=10, max_depth=2, enemy_range=2, n_enemies=(1, 2),
                        kinds=("static", "rotate", "patrol", "patrol_scan")),
    # 20×20 적 수 커리큘럼: 0명 → 1~2명 → 2~4명
    "random20_r2_e0": dict(size=20, max_depth=3, enemy_range=2, n_enemies=(0, 0)),
    "random20_r2_e1": dict(size=20, max_depth=3, enemy_range=2, n_enemies=(1, 2),
                           kinds=("static", "rotate", "patrol", "patrol_scan")),
    "random20_r2": dict(size=20, max_depth=3, enemy_range=2, n_enemies=(2, 4),
                        kinds=("static", "rotate", "patrol", "patrol_scan")),
    # 2026-11-28 확장 1번: random20_r2와 같은 적 설정(시야 2칸, 2~4명) + 실외 테두리 · 창문 · 정문 (start_outside와 함께 사용)
    "random20_ret_r2": dict(size=20, max_depth=3, enemy_range=2, n_enemies=(2, 4), outdoor=True,
                            kinds=("static", "rotate", "patrol", "patrol_scan")),
}
