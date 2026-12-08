"""적의 행동 규칙 (동적 장애물).

종류
    static       고정 감시: 한 방향만 본다
    rotate       회전 보초: 제자리에서 period 스텝마다 시계 방향으로 90도 돈다
    patrol       순찰(전방 주시): 경로를 왕복하며 period 스텝마다 한 칸 이동, 진행 방향만 본다
    patrol_scan  순찰(수색): 순찰하면서 매 스텝 앞 → 왼쪽 → 앞 → 오른쪽을 번갈아 살핀다
"""

from dataclasses import dataclass

from envs.maps import DIRECTIONS

CLOCKWISE = ["N", "E", "S", "W"]
NAME_OF = {v: k for k, v in DIRECTIONS.items()}
DYNAMIC_KINDS = ("rotate", "patrol", "patrol_scan")


def turn(facing, quarter_turns):
    """quarter_turns: +1 = 시계 방향 90도, -1 = 반시계 방향 90도."""
    return CLOCKWISE[(CLOCKWISE.index(facing) + quarter_turns) % 4]


@dataclass
class EnemyState:
    pos: tuple
    facing: str
    view_range: int
    kind: str = "static"
    path: tuple = ()
    period: int = 1
    path_idx: int = 0
    path_dir: int = 1
    heading: str = "N"   # 순찰 중 진행 방향 (patrol_scan은 이 방향을 기준으로 좌우를 살핌)
    alerted: bool = False  # 근접 소음을 들음 → 다음 스텝에 드론 쪽으로 돌아봄

    @classmethod
    def from_spec(cls, spec):
        state = cls(pos=spec.pos, facing=spec.facing, view_range=spec.view_range, kind=spec.kind,
                    path=tuple(spec.path), period=spec.period, heading=spec.facing)
        if state.path:
            state.path_idx = state.path.index(spec.pos)
            # 경로 끝에서 시작하면 반대쪽으로 출발
            state.path_dir = 1 if state.path_idx + 1 < len(state.path) else -1
        return state

    @property
    def dynamic(self):
        return self.kind in DYNAMIC_KINDS

    def update(self, t, blocked):
        """t: 지난 스텝 수. blocked(pos): 그 칸에 다른 물체(드론, 다른 적)가 있으면 True."""
        if self.kind == "rotate":
            if t % self.period == 0:
                self.facing = turn(self.facing, 1)
        elif self.kind in ("patrol", "patrol_scan"):
            if t % self.period == 0 and len(self.path) > 1:
                nxt = self.path_idx + self.path_dir
                if not 0 <= nxt < len(self.path):        # 경로 끝 → 되돌아감
                    self.path_dir *= -1
                    nxt = self.path_idx + self.path_dir
                target = self.path[nxt]
                self.heading = NAME_OF[(target[0] - self.pos[0], target[1] - self.pos[1])]
                if not blocked(target):                  # 막혀 있으면 이번에는 제자리에서 대기
                    self.pos, self.path_idx = target, nxt
            if self.kind == "patrol":
                self.facing = self.heading
            else:
                self.facing = turn(self.heading, (0, -1, 0, 1)[t % 4])

    def face_toward(self, target, rng):
        """target 쪽으로 돌아본다. 대각선이면 4방향 중 두 후보(예: 동 · 남) 가운데 하나를 무작위로 고른다.
        90도 시야 원뿔은 대각선 칸을 두 방향 모두에서 포함하므로 어느 쪽이든 target이 시야에 들어온다."""
        dx, dy = target[0] - self.pos[0], target[1] - self.pos[1]
        horizontal = "E" if dx > 0 else "W"
        vertical = "S" if dy > 0 else "N"
        if abs(dx) > abs(dy):
            self.facing = horizontal
        elif abs(dy) > abs(dx):
            self.facing = vertical
        else:
            self.facing = (horizontal, vertical)[int(rng.integers(2))]

    def possible_facings(self):
        """이 적이 언젠가 바라볼 수 있는 (위치, 방향) 목록 — 맵 검사용."""
        if self.kind == "static":
            return [(self.pos, self.facing)]
        if self.kind == "rotate":
            return [(self.pos, d) for d in CLOCKWISE]
        if self.kind == "patrol":
            axis = [self.heading, turn(self.heading, 2)]
            return [(p, d) for p in self.path for d in axis]
        return [(p, d) for p in self.path for d in CLOCKWISE]
