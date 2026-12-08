"""실내 CQB 정찰 드론 탐색 환경 (Gymnasium).

에이전트(드론)는 2D 그리드 위를 상하좌우로 움직이며, 센서 반경 안의 타일만 볼 수 있다(부분 관측).
관측은 드론이 지금까지 스스로 만든 지도(알려진 벽/통로/문/틈, 방문 기록, 현재 위치, 발견한 적과 감시 구역)이다.

맵 종류
    고정 맵   (maps.MAPS)        : 매 에피소드 같은 건물
    무작위 맵 (maps.RANDOM_MAPS) : 매 에피소드 새 건물 생성 + 풀 수 있는 맵인지 검사

귀환 임무 (return_home=True, 실외 테두리가 있는 맵)
    실외에서 출발 → 문 · 창문 · 틈으로 진입 → 내부 탐색률 목표 달성 → 출발점으로 돌아와야 성공
"""

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from envs.enemies import EnemyState
from envs.mapgen import generate_building
from envs.maps import (
    CHAR_TO_TILE,
    DIRECTIONS,
    DOOR_CLOSED,
    DOOR_OPEN,
    EMPTY,
    GAP,
    MAPS,
    OUTSIDE,
    RANDOM_MAPS,
    WALL,
    WINDOW_CLOSED,
    WINDOW_OPEN,
    MapSpec,
)

# 행동: 0=상, 1=우, 2=하, 3=좌
ACTIONS = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}

# 관측 채널
CH_WALL = 0          # 알려진 벽
CH_FREE = 1          # 알려진 통로(빈칸, 열린 문)
CH_DOOR_CLOSED = 2   # 알려진 닫힌 문
CH_GAP = 3           # 알려진 우회 틈
CH_VISITED = 4       # 방문 횟수 (같은 칸에 머문 스텝 수, VISIT_CAP에서 1.0)
CH_AGENT = 5         # 현재 위치
CH_ENEMY = 6         # 발견한 적의 (마지막으로 본) 위치
CH_DANGER = 7        # 지금 알고 있는 감시 구역 (고정형은 한 번 보면 계속, 움직이는 적은 보이는 동안만)
N_CHANNELS = 8
# 귀환 임무에서만 추가되는 채널
CH_OUTSIDE = 8       # 알려진 실외 칸
CH_HOME = 9          # 출발점(귀환 목표)
CH_RETURNING = 10    # 귀환 단계면 전체가 1
N_CHANNELS_RETURN = 11

# 빛(시야)이 통과하는 타일
TRANSPARENT = (EMPTY, DOOR_OPEN, GAP, OUTSIDE, WINDOW_OPEN)
# 드론이 지나갈 수 있는 타일
PASSABLE = (EMPTY, DOOR_OPEN, GAP, OUTSIDE, WINDOW_OPEN)

VISIT_CAP = 10  # 방문 횟수 채널 정규화 상한
REVISIT_FREE_LIMIT = 2  # 같은 칸에 이 횟수까지는 벌점 없음 (지나갔다가 되돌아오는 길)

MAX_GENERATION_TRIES = 1000  # 20×20 + 적 여러 명은 채택까지 평균 26번, 드물게 100번 이상 걸림
MIN_START_DIST_TO_ENEMY = 3  # 무작위 시작 위치는 적과 이 거리(체비셰프) 이상 떨어진 곳


def bresenham(x0, y0, x1, y1):
    """(x0,y0)에서 (x1,y1)까지 직선 위의 칸 목록 (양 끝 포함)."""
    cells = []
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        cells.append((x0, y0))
        if x0 == x1 and y0 == y1:
            return cells
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


class CQBEnv(gym.Env):
    metadata = {"render_modes": ["ansi"], "render_fps": 6}

    def __init__(
        self,
        map_name="basic10",
        sensor_radius=2,
        max_steps=200,
        target_explore=0.9,
        target_relative=False,   # True면 성공 기준 = '이 맵에서 안전하게 볼 수 있는 칸'의 target_explore 비율
        min_safe_explore=0.9,    # target_relative일 때, 안전 탐색 가능 비율이 이 값 이상인 맵만 채택
        shot_remaining_penalty=False,  # 격추 시 남은 스텝만큼 스텝 벌점도 함께 → 일부러 격추당하는 '자폭'이 이득이 될 수 없음
        obs_mode="global",   # "global": 맵 전체 좌표 그대로 / "ego": 드론이 항상 가운데 오도록 이동시킨 지도
        noise_detect=False,  # 근접 발각: 적 주변 8칸에 들어가면 소음으로 들킴 → 다음 스텝 적이 돌아봄 → 그때도 8칸 안이면 격추
        block_corners=False,  # 벽 모서리 사이로 대각선 시야가 새는 것을 막음 (드론 센서 · 적 시야 모두)
        obs_uint8=False,     # 관측을 0~255 정수(uint8)로 → DQN 경험 저장 메모리 1/4 (큰 맵용)
        return_home=False,   # 귀환 임무: 탐색 목표 달성 후 출발점으로 돌아와야 성공 (실외 테두리 맵 전용)
        shot_delay=False,    # 조준 시간: 적 시야에 들어가면 발견만 되고, 다음 스텝에도 그 적의 시야 안이면 격추
        noise_aim=False,     # 소음은 '돌아보기'만: 소리를 들은 적은 드론 쪽으로 돌아볼 뿐 바로 쏘지 않음
                             # → 이후 격추는 시야 규칙(shot_delay면 시야 안 2스텝 연속)으로만 판정
        return_no_revisit=False,  # 귀환 단계에서는 재방문 벌점 없음 (돌아가는 길은 원래 지나온 길이라 벌점 대상이 아님)
        return_no_reveal=False,  # 귀환 단계에서는 새 칸 발견 보상 없음 (귀환 중 '계속 탐색'이 이득이 되지 않게)
        start_outside=False,  # 실외 테두리 맵에서 귀환 없이도 건물 밖(실외 칸)에서 출발, 관측 11채널(실외 채널 포함)
        r_frontier=0.0,      # 프런티어 보상 계수 (0이면 끔). 잠재함수 기반 보상 성형(Ng et al., 1999):
                             #   Φ(s) = -r_frontier × (드론이 아는 지도에서 가장 가까운 미탐색 경계까지 거리)
                             #   보상 += γΦ(s') - Φ(s) → 경계에 한 칸 다가가면 약 +r_frontier, 멀어지면 약 -r_frontier
                             #   (제자리 맴돌기로 누적 이득을 얻을 수 없고, 최적 정책은 바뀌지 않음)
        frontier_gamma=0.99,  # 성형에 쓰는 할인율 (학습 알고리즘의 gamma와 같아야 정책 불변이 성립)
        frontier_obs=False,  # 관측에 '탐색 경계' 채널 1개 추가 (마지막 채널): 드러난 통과 가능 칸 중
                             #   상하좌우에 아직 안 드러난 칸이 붙은 칸 = 1. 드론이 아는 정보만 사용.
                             #   (기존 8채널 모델과 관측 크기가 달라 호환 안 됨 → 끄면 기존과 완전히 같음)
        frontier_action=False,  # 5번째 행동 '경계로 한 걸음' 추가: 드론이 아는 지도에서 가장 가까운 탐색 경계까지
                             #   최단 경로의 첫 한 칸으로 이동 (알고 있는 감시 구역·적은 피함, 경계가 없으면 제자리).
                             #   계층형 탐색(학습 정책 + 고전 경로 계획, 예: Chaplot et al. 2020 Active Neural SLAM)을
                             #   한 걸음 단위 행동으로 단순화. 끄면 기존 4행동과 완전히 같음
        safety_shield=False,  # 안전 방패 (Alshiekh et al. 2018 'Safe RL via Shielding'): 고른 행동이 드론이 아는
                             #   위험 칸(알고 있는 적 감시 구역 + 알고 있는 적의 옆 8칸 = 소음으로 들키는 칸)으로 들어가면
                             #   안전한 행동(제자리 → 상하좌우 순)으로 바꿔 실행. 안전한 대안이 없으면 원래 행동 그대로.
                             #   경계 자동 이동의 경로 계획도 소음 칸을 피함. 끄면 기존과 완전히 같음
        smart_escape=False,  # 똑똑한 탈출 (안전 방패와 함께): 드론이 아는 감시 구역 안에 있을 때(= 들킨 직후)만
                             #   제자리·상하좌우 중 '적이 다음 스텝에 돌거나 한 칸 움직여도 못 보는 칸' → '지금 감시 구역 밖' →
                             #   '가장 가까운 아는 적에게서 먼 칸' 순으로 가장 나은 칸으로 피함. 끄면 기존과 완전히 같음
        enemy_memory=0,      # 움직이는 적 기억 (스텝 수): 센서 밖으로 나간 움직이는 적을 마지막으로 본 위치·방향으로
                             #   이 스텝 수 동안 기억해 감시 구역 관측·방패·경계 경로에 반영 (실제 현재 위치는 쓰지 않음). 0 = 기존
        cautious_action=False,  # 행동 '조심스러운 경계 이동' 추가 (frontier_action 다음 번호): 경계 경로를 찾을 때
                             #   움직이는 적이 다음 스텝에 돌거나 한 칸 움직여 볼 수 있는 칸까지 피함(예측 위험).
                             #   그런 경로가 없으면 제자리. 끄면 기존과 완전히 같음
        wait_action=False,   # 행동 '제자리 대기' 추가 (맨 마지막 번호): 순찰하는 적이 지나가기를 기다림. 끄면 기존과 같음
        home_action=False,   # 행동 '출발점으로 한 걸음' 추가 (대기 다음, 맨 마지막 번호, 2026-11-28): 드론이 아는 통과 가능 칸만으로
                             #   출발점까지 최단 경로의 첫 한 칸 (경계로 한 걸음과 같은 위험 회피 규칙). 경로가 없으면 제자리.
                             #   귀환 임무용. 끄면 기존과 완전히 같음
        frontier_risk_cost=0,  # (2026-12-01) '경계로 한 걸음'·'출발점으로 한 걸음' 경로 비용: 움직이는 적이 다음 스텝에 돌거나
                             #   한 칸 움직여 볼 수 있는 칸(예측 위험)을 지날 때 1칸당 이 값만큼 추가 비용(막지는 않음 → 우회가
                             #   너무 멀면 그냥 지나감). 안전 방패의 '지금 위험 칸'은 기존대로 막음. 0 = 기존과 완전히 같음
        risk_wait=0,         # (2026-12-01, frontier_risk_cost와 함께) '경계로/출발점으로 한 걸음'의 다음 칸이 예측 위험 칸이고
                             #   지금 칸은 예측 위험 밖이면, 최대 이 스텝 수만큼 연달아 제자리에서 기다림(순찰하는 적이 지나가길).
                             #   그 뒤에도 그대로면 지나감. 0 = 기존과 완전히 같음
        risk_cost2=0,        # (2026-12-02, frontier_risk_cost와 함께) 2걸음 앞 위험 예측: 움직이는 적이 두 칸 움직인 뒤 볼 수
                             #   있는 칸(한 칸 예측 위험에는 안 들어가는 칸)을 지날 때 1칸당 이 값만큼 추가 비용. 0 = 기존과 완전히 같음
        hide_action=False,   # (2026-12-02) 행동 '숨기' 추가 ('출발점으로 한 걸음' 바로 앞 번호): 드론이 아는 움직이는 적이 두 걸음
                             #   안에 볼 수 없는 가장 가까운 칸으로 한 걸음(지금 위험 칸은 지나지 않음). 이미 그런 칸이면 제자리.
                             #   없으면 다음 스텝 예측 위험 밖 칸으로. 끄면 기존과 완전히 같음
        home_only_returning=False,  # (2026-11-30) '출발점으로 한 걸음'은 귀환 단계에서만 쓸 수 있음. 학습 쪽(home_mask.py)이
                             #   탐색 중에는 이 행동을 고르지 못하게 가림. 그래도 들어오면 제자리(한 스텝 낭비). 끄면 기존과 같음
        predict_obs=False,   # 관측에 '예측 위험' 채널 1개 추가 (맨 마지막 채널): 드론이 아는(보이는·기억 중인) 적 기준으로
                             #   다음 스텝에 위험해질 수 있는 칸 = 1 (지금 감시 구역 + 적 옆 8칸 + 움직이는 적이 돌거나
                             #   한 칸 움직여 볼 수 있는 칸, _unsafe_cells(predict=True)와 같음). 끄면 기존과 완전히 같음
        render_mode=None,
        # 보상 설정
        r_reveal=0.3,        # 새로 드러난 칸 1개당
        r_step=-0.05,        # 매 스텝
        r_collision=-0.5,    # 벽/닫힌 문/적에 부딪힘 (제자리 유지)
        r_shot=-15.0,        # 적 감시 구역 진입 → 격추 (실패, 종료). 맴도는 벌점 누적보다 커야 '자폭' 해킹이 안 생김
        r_gap=2.0,           # 우회 틈 통과 (틈마다 에피소드당 1회만)
        r_revisit=-0.05,     # 같은 칸에 3번째 이상 머물 때마다 (제자리 왕복·벽 박기 방지)
        r_success=20.0,      # 목표 탐색률 달성 (귀환 임무에서는 출발점 귀환) → 성공, 종료
        r_explore_done=10.0,  # 귀환 임무: 목표 탐색률 달성 → 귀환 단계 시작
        r_spotted=0.0,       # 적에게 들킴(조준 시간 규칙의 첫 발견 스텝)마다. 0 = 기존 (격추될 때만 벌점)
        r_home=0.1,          # 귀환 임무: 귀환 단계에서 출발점까지 거리가 한 칸 줄 때마다 (멀어지면 같은 만큼 감점)
    ):
        super().__init__()
        self.map_name = map_name
        if map_name in MAPS:
            self.fixed_spec: MapSpec | None = MAPS[map_name]
            self.gen_kwargs = None
            self.height, self.width = len(self.fixed_spec.layout), len(self.fixed_spec.layout[0])
        elif map_name in RANDOM_MAPS:
            self.fixed_spec = None
            self.gen_kwargs = RANDOM_MAPS[map_name]
            self.height = self.width = self.gen_kwargs["size"]
        else:
            raise ValueError(f"알 수 없는 맵: {map_name}")

        self.sensor_radius = sensor_radius
        self.noise_detect = noise_detect
        self.shot_delay = shot_delay
        self.return_no_revisit = return_no_revisit
        self.block_corners = block_corners
        self.max_steps = max_steps
        self.target_explore = target_explore
        self.target_relative = target_relative
        self.min_safe_explore = min_safe_explore
        self.shot_remaining_penalty = shot_remaining_penalty
        self.noise_aim = noise_aim
        self.r_frontier = r_frontier
        self.frontier_gamma = frontier_gamma
        self.render_mode = render_mode
        self.r_reveal = r_reveal
        self.r_step = r_step
        self.r_collision = r_collision
        self.r_shot = r_shot
        self.r_gap = r_gap
        self.r_revisit = r_revisit
        self.r_success = r_success
        self.r_explore_done = r_explore_done
        self.r_home = r_home
        self.r_spotted = r_spotted
        self.return_home = return_home
        self.start_outside = start_outside or return_home
        self.return_no_reveal = return_no_reveal
        if self.start_outside and not (self.gen_kwargs or {}).get("outdoor"):
            raise ValueError("귀환 임무 · 실외 출발은 실외 테두리가 있는 맵(예: random12_ret)에서만 쓸 수 있습니다.")

        if obs_mode not in ("global", "ego"):
            raise ValueError(f"알 수 없는 obs_mode: {obs_mode}")
        self.obs_mode = obs_mode
        # ego 모드: (2H-1)x(2W-1) 크기로, 드론이 어디에 있든 맵 전체가 들어가면서 드론은 항상 정중앙
        obs_h, obs_w = (2 * self.height - 1, 2 * self.width - 1) if obs_mode == "ego" else (self.height, self.width)

        self.obs_uint8 = obs_uint8
        self.n_channels = N_CHANNELS_RETURN if self.start_outside else N_CHANNELS
        self.frontier_obs = frontier_obs
        self.ch_frontier = self.n_channels if frontier_obs else None  # 탐색 경계 채널 번호 (마지막)
        if frontier_obs:
            self.n_channels += 1
        self.predict_obs = predict_obs
        self.ch_predict = self.n_channels if predict_obs else None  # 예측 위험 채널 번호 (맨 마지막)
        if predict_obs:
            self.n_channels += 1
        self.frontier_action = frontier_action
        self.frontier_moves = 0  # 이번 에피소드에서 '경계로 한 걸음'을 고른 횟수
        self.safety_shield = safety_shield
        self.smart_escape = smart_escape
        self.enemy_memory = enemy_memory
        self.shield_uses = 0     # 이번 에피소드에서 안전 방패가 행동을 바꾼 횟수
        # 행동 번호: 0~3 상하좌우 → (경계로 한 걸음) → (조심스러운 경계 이동) → (제자리 대기), 켠 것만 차례로
        n_act = len(ACTIONS)
        self.act_frontier = n_act if frontier_action else None
        n_act += 1 if frontier_action else 0
        self.act_cautious = n_act if cautious_action else None
        n_act += 1 if cautious_action else 0
        self.act_wait = n_act if wait_action else None
        n_act += 1 if wait_action else 0
        # (2026-12-02) '숨기' 행동은 '출발점으로 한 걸음' 바로 앞 번호 (home_mask.py가 출발점 행동을 맨 마지막으로 가정)
        self.act_hide = n_act if hide_action else None
        n_act += 1 if hide_action else 0
        self.hide_moves = 0      # 이번 에피소드에서 '숨기'를 고른 횟수
        self.act_home = n_act if home_action else None
        n_act += 1 if home_action else 0
        self.home_only_returning = home_only_returning
        self.frontier_risk_cost = frontier_risk_cost
        self.risk_wait = risk_wait
        self.risk_cost2 = risk_cost2
        self._risk_waits = 0     # 지금까지 연달아 기다린 스텝 수
        self.risk_wait_steps = 0  # 이번 에피소드에서 '잠깐 기다리기'로 제자리에 있은 스텝 수
        self.home_moves = 0      # 이번 에피소드에서 '출발점으로 한 걸음'을 고른 횟수
        self.cautious_moves = 0  # 이번 에피소드에서 '조심스러운 경계 이동'을 고른 횟수
        self.wait_moves = 0      # 이번 에피소드에서 '제자리 대기'를 고른 횟수
        self.action_space = spaces.Discrete(n_act)
        shape = (self.n_channels, obs_h, obs_w)
        if obs_uint8:
            self.observation_space = spaces.Box(low=0, high=255, shape=shape, dtype=np.uint8)
        else:
            self.observation_space = spaces.Box(low=0.0, high=1.0, shape=shape, dtype=np.float32)
        self.generation_tries = 0  # 마지막 reset에서 풀 수 있는 맵이 나올 때까지 생성한 횟수

    # ------------------------------------------------------------------ 맵 준비
    def _load_map(self, spec: MapSpec):
        """레이아웃을 그리드로 바꾸고 적 감시 구역, 탐색 대상, 시작 위치를 계산. 시작 위치를 못 찾으면 False."""
        self.grid = np.zeros((self.height, self.width), dtype=np.int8)
        self.start_pos = None
        for y, row in enumerate(spec.layout):
            for x, ch in enumerate(row):
                self.grid[y, x] = CHAR_TO_TILE[ch]
                if ch == "S":
                    self.start_pos = (x, y)
        self.layout = spec.layout
        self.enemies = [EnemyState.from_spec(e) for e in spec.enemies]
        self.path_cells = {p for e in self.enemies for p in e.path}
        self._refresh_enemy_views()

        # 탐색 대상: 벽 · 실외 · 움직이지 않는 적의 위치를 제외한 모든 칸 (건물 내부)
        self.explorable = (self.grid != WALL) & (self.grid != OUTSIDE)
        for e in self.enemies:
            if not e.path:
                self.explorable[e.pos[1], e.pos[0]] = False
        self.n_explorable = int(self.explorable.sum())

        if self.start_pos is None:
            self.start_pos = self._random_start()
        if self.return_home and self.start_pos is not None:
            self.home_dist = self._distances_from(self.start_pos)
        return self.start_pos is not None

    def _distances_from(self, origin):
        """origin에서 각 칸까지 지나갈 수 있는 칸으로만 이동할 때의 최단 거리 (도달 불가 = 큰 값)."""
        dist = np.full(self.grid.shape, 10_000, dtype=np.int32)
        dist[origin[1], origin[0]] = 0
        queue = deque([origin])
        while queue:
            x, y = queue.popleft()
            for dx, dy in ACTIONS.values():
                nx, ny = x + dx, y + dy
                if self._in_bounds(nx, ny) and dist[ny, nx] > dist[y, x] + 1 and self.grid[ny, nx] in PASSABLE:
                    dist[ny, nx] = dist[y, x] + 1
                    queue.append((nx, ny))
        return dist

    def _random_start(self):
        """적 감시 구역 밖이면서 적과 충분히 떨어진 빈 칸 중 하나 (귀환 임무는 실외 칸 중에서)."""
        enemy_cells = self.enemy_pos | self.path_cells
        # 움직이는 적이 있으면, 나중에라도 감시할 수 있는 칸은 출발점에서 제외 (출발하자마자 피할 수 없는 격추 방지)
        unsafe = self._coverage() if any(e.dynamic for e in self.enemies) else self.danger
        start_tile = OUTSIDE if self.start_outside else EMPTY
        candidates = [
            (x, y) for y in range(self.height) for x in range(self.width)
            if self.grid[y, x] == start_tile and (x, y) not in enemy_cells and (x, y) not in unsafe
            and all(max(abs(x - ex), abs(y - ey)) >= MIN_START_DIST_TO_ENEMY for ex, ey in enemy_cells)
        ]
        if not candidates:
            return None
        return candidates[int(self.np_random.integers(len(candidates)))]

    def _in_bounds(self, x, y):
        return 0 <= x < self.width and 0 <= y < self.height

    def _line_of_sight(self, x0, y0, x1, y1):
        """두 칸 사이에 시야를 막는 타일이 없으면 True (양 끝 칸은 검사하지 않음)."""
        line = bresenham(x0, y0, x1, y1)
        for x, y in line[1:-1]:
            if self.grid[y, x] not in TRANSPARENT:
                return False
        if self.block_corners:
            # 대각선으로 한 칸 넘어갈 때 양옆이 모두 벽이면, 벽 모서리 사이로 새는 시야로 보고 막음
            for (ax, ay), (bx, by) in zip(line, line[1:]):
                if (ax != bx and ay != by
                        and self.grid[ay, bx] not in TRANSPARENT and self.grid[by, ax] not in TRANSPARENT):
                    return False
        return True

    def _view_from(self, pos, facing, view_range):
        """pos에서 facing 방향을 볼 때 90도 원뿔 안에서 시야가 닿는 칸 집합."""
        ex, ey = pos
        fx, fy = DIRECTIONS[facing]
        cells = set()
        for y in range(self.height):
            for x in range(self.width):
                dx, dy = x - ex, y - ey
                forward = dx * fx + dy * fy           # 바라보는 방향으로의 거리
                side = abs(dx * fy - dy * fx)         # 옆으로 벗어난 거리
                if 0 < forward <= view_range and side <= forward:
                    if self.grid[y, x] in PASSABLE and self._line_of_sight(ex, ey, x, y):
                        cells.add((x, y))
        return cells

    def _enemy_view(self, enemy):
        return self._view_from(enemy.pos, enemy.facing, enemy.view_range)

    def _refresh_enemy_views(self):
        """적의 현재 위치 · 방향으로 감시 구역을 다시 계산 (움직이는 적은 매 스텝)."""
        self.enemy_pos = {e.pos for e in self.enemies}
        self.enemy_views = [self._enemy_view(e) for e in self.enemies]
        self.danger = set().union(*self.enemy_views) if self.enemy_views else set()

    def _coverage(self):
        """적들이 언젠가 감시할 수 있는 모든 칸 (회전 · 순찰까지 포함) — 맵 검사용."""
        cells = set()
        for e in self.enemies:
            for pos, facing in e.possible_facings():
                cells |= self._view_from(pos, facing, e.view_range)
        return cells

    @staticmethod
    def _adjacent(a, b):
        """a를 둘러싼 8칸 안에 b가 있으면 True."""
        return max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1

    def _update_enemies(self):
        """적 행동 갱신. 반환값: 근접 발각으로 격추됐는지.
        ① 지난 스텝에 소음을 들은 적은 (평소 행동 대신) 드론 쪽으로 돌아보고, 드론이 여전히 8칸 안이면 격추
           (noise_aim이면 돌아보기만 하고 바로 쏘지 않음 → 시야 규칙으로 판정)
        ② 나머지 적은 평소대로 회전 · 순찰
        ③ 지금 8칸 안에 드론이 있는 적은 소음을 들음 → 다음 스텝에 ①"""
        noise_shot = False
        changed = False
        for e in self.enemies:
            if e.alerted:
                e.face_toward(self.agent, self.np_random)
                e.alerted = False
                changed = True
                if not self.noise_aim:   # noise_aim이면 돌아보기만 하고, 격추는 아래 시야 판정에 맡김
                    noise_shot = noise_shot or self._adjacent(e.pos, self.agent)
            elif e.dynamic:
                others = {o.pos for o in self.enemies if o is not e}
                e.update(self.steps, lambda p, others=others: p == self.agent or p in others)
                changed = True
        if changed:
            self._refresh_enemy_views()
        if self.noise_detect and not noise_shot:
            for e in self.enemies:
                if self._adjacent(e.pos, self.agent):
                    e.alerted = True
                    self.detections += 1
        return noise_shot

    def _visible_cells(self, pos):
        """pos에서 센서 반경(정사각형) 안에 시야가 닿는 칸들."""
        ax, ay = pos
        r = self.sensor_radius
        for y in range(max(0, ay - r), min(self.height, ay + r + 1)):
            for x in range(max(0, ax - r), min(self.width, ax + r + 1)):
                if self._line_of_sight(ax, ay, x, y):
                    yield x, y

    def max_safe_explore(self):
        """적 감시 구역을 피해 갈 수 있는 모든 칸에서 센서를 켰을 때의 탐색률 (이 맵에서 가능한 최대치).
        고정형 적의 감시 구역과 적 위치 · 순찰 경로는 지나갈 수 없다고 본다
        (회전 · 순찰하는 적의 시야는 타이밍을 맞추면 피할 수 있으므로 막지 않음)."""
        blocked = self.enemy_pos | self.path_cells
        for e, view in zip(self.enemies, self.enemy_views):
            if not e.dynamic:
                blocked = blocked | view
        if self.noise_detect:   # 적 위치 · 순찰 경로 주변 8칸(소음 구역)도 지나가지 않는다고 봄
            blocked = blocked | {(x + dx, y + dy) for x, y in self.enemy_pos | self.path_cells
                                 for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
        seen = np.zeros_like(self.explorable)
        queue, reached = deque([self.start_pos]), {self.start_pos}
        while queue:
            pos = queue.popleft()
            for x, y in self._visible_cells(pos):
                seen[y, x] = True
            for dx, dy in ACTIONS.values():
                nx, ny = pos[0] + dx, pos[1] + dy
                nxt = (nx, ny)
                if (self._in_bounds(nx, ny) and nxt not in reached and self.grid[ny, nx] in PASSABLE
                        and nxt not in blocked):
                    reached.add(nxt)
                    queue.append(nxt)
        return float((seen & self.explorable).sum()) / self.n_explorable

    def _gap_watched(self):
        cells = self._coverage() if any(e.dynamic for e in self.enemies) else self.danger
        return any(self.grid[y, x] == GAP for x, y in cells)

    def _prepare_map(self):
        if self.fixed_spec is not None:
            self._load_map(self.fixed_spec)
            self.generation_tries = 1
            self._set_goal()
            return
        # 채택 기준: 상대 목표면 min_safe_explore(기본 0.9), 아니면 목표 탐색률 자체
        min_safe = self.min_safe_explore if self.target_relative else self.target_explore
        for tries in range(1, MAX_GENERATION_TRIES + 1):
            spec = generate_building(self.np_random, **self.gen_kwargs)
            # 채택 조건: 시작 위치가 있고, 우회 틈은 적에게 감시당하지 않으며(틈 = 안전한 우회로),
            # 안전하게 목표 탐색률에 도달 가능해야 함
            if (self._load_map(spec) and not self._gap_watched()
                    and self.max_safe_explore() >= min_safe):
                self.generation_tries = tries
                self._set_goal()
                return
        raise RuntimeError("풀 수 있는 맵을 생성하지 못했습니다. 생성기 설정을 확인하세요.")

    def _set_goal(self):
        """이번 맵의 성공 기준 탐색률. 상대 목표면 '안전하게 볼 수 있는 칸'의 target_explore 비율."""
        if self.target_relative:
            self.goal = self.target_explore * self.max_safe_explore()
        else:
            self.goal = self.target_explore

    # ------------------------------------------------------------------ Gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._prepare_map()

        self.agent = self.start_pos
        self.revealed = np.zeros_like(self.grid, dtype=bool)
        self.visited = np.zeros_like(self.grid, dtype=bool)
        self.visited[self.agent[1], self.agent[0]] = True
        self.visit_count = np.zeros(self.grid.shape, dtype=np.int32)
        self.visit_count[self.agent[1], self.agent[0]] = 1
        self.enemy_seen = [None] * len(self.enemies)      # 마지막으로 본 위치
        self.enemy_visible = [False] * len(self.enemies)  # 지금 센서에 보이는지
        self.enemy_seen_facing = [None] * len(self.enemies)  # 마지막으로 봤을 때 바라보던 방향 (적 기억용)
        self.enemy_seen_step = [None] * len(self.enemies)    # 마지막으로 본 스텝 (적 기억용)
        self.gaps_used = set()
        self.steps = 0
        self.collisions = 0
        self.frontier_moves = 0
        self.cautious_moves = 0
        self.wait_moves = 0
        self.home_moves = 0
        self.shield_uses = 0
        self._risk_waits = 0
        self.risk_wait_steps = 0
        self.hide_moves = 0
        self._view_cache = {}   # 예측 방패용: (위치, 방향, 시야) → 감시 칸 (맵이 바뀌는 reset마다 비움)
        self.detections = 0
        self.aiming = [False] * len(self.enemies)   # 조준 시간 규칙: 지난 스텝에 드론을 시야에 넣은 적
        self.spotted = 0
        self.episode_reward = 0.0
        self.returning = False       # 귀환 임무: 탐색 목표를 채우고 출발점으로 돌아가는 중인지
        self._reveal()
        self.frontier_dist = self._frontier_dist() if self.r_frontier else 0
        return self._get_obs(), self._get_info()

    def step(self, action):
        self.steps += 1
        reward = self.r_step
        terminated = False
        shot_down = False
        success = False

        if int(action) not in (self.act_frontier, self.act_home):
            self._risk_waits = 0  # 다른 행동을 고르면 '잠깐 기다리기' 횟수 새로 셈
        if int(action) == self.act_frontier:
            dx, dy = self._frontier_step()
            self.frontier_moves += 1
        elif int(action) == self.act_cautious:
            dx, dy = self._frontier_step_with(self._unsafe_cells(predict=True))  # 경로가 없으면 (0, 0) = 제자리
            self.cautious_moves += 1
        elif int(action) == self.act_wait:
            dx, dy = 0, 0
            self.wait_moves += 1
        elif int(action) == self.act_hide:
            dx, dy = self._hide_step()
            self.hide_moves += 1
        elif int(action) == self.act_home:
            dx, dy = (0, 0) if (self.home_only_returning and not self.returning) else self._home_step()
            self.home_moves += 1
        else:
            dx, dy = ACTIONS[int(action)]
        if self.safety_shield:
            dx, dy = self._shield(dx, dy)
        nx, ny = self.agent[0] + dx, self.agent[1] + dy

        if (not self._in_bounds(nx, ny)
                or self.grid[ny, nx] not in PASSABLE
                or (nx, ny) in self.enemy_pos):
            # 충돌: 제자리 유지
            reward += self.r_collision
            self.collisions += 1
        else:
            self.agent = (nx, ny)
            self.visited[ny, nx] = True
            if self.grid[ny, nx] == GAP and (nx, ny) not in self.gaps_used:
                # 같은 틈을 왕복하며 보상을 반복 획득하지 못하도록 1회만 지급
                self.gaps_used.add((nx, ny))
                reward += self.r_gap
        # 충돌로 제자리에 머물러도 횟수가 늘어 관측이 바뀐다 → 같은 행동을 무한 반복하는 고리를 끊음
        self.visit_count[self.agent[1], self.agent[0]] += 1
        if (self.visit_count[self.agent[1], self.agent[0]] >= REVISIT_FREE_LIMIT + 1
                and not (self.return_no_revisit and self.returning)):
            # 되돌아가는 길(2번째 방문)까지는 허용하고, 그 이상 맴돌면 벌점
            reward += self.r_revisit

        # 드론이 움직인 뒤 적도 움직이고(회전 · 순찰 · 소음에 돌아보기), 바뀐 감시 구역으로 격추 여부를 판정
        noise_shot = False
        if self.noise_detect or any(e.dynamic for e in self.enemies):
            noise_shot = self._update_enemies()

        if self.shot_delay:
            # 처음 시야에 들어간 스텝은 '발견'만, 같은 적의 시야에 다음 스텝에도 있으면 조준 · 격발 완료 → 격추
            in_view = [self.agent in view for view in self.enemy_views]
            sight_shot = any(aim and seen for aim, seen in zip(self.aiming, in_view))
            newly_spotted = sum(seen and not aim for aim, seen in zip(self.aiming, in_view))
            self.spotted += newly_spotted
            reward += self.r_spotted * newly_spotted
            self.aiming = in_view
        else:
            sight_shot = self.agent in self.danger

        if noise_shot or sight_shot:
            reward += self.r_shot
            if self.shot_remaining_penalty:
                # 남은 시간 동안 버텼을 때 받을 스텝 벌점을 한꺼번에 → 자폭은 '끝까지 버티기 + 격추'가 되어 항상 손해
                reward += self.r_step * (self.max_steps - self.steps)
            terminated = True
            shot_down = True
        else:
            newly = self._reveal()
            if not (self.return_no_reveal and self.returning):
                reward += self.r_reveal * newly
            if self.r_frontier and not self.returning:
                # 프런티어 보상 (잠재함수 기반): γΦ(s') - Φ(s), Φ = -r_frontier × 경계까지 거리
                d = self._frontier_dist()
                reward += self.r_frontier * (self.frontier_dist - self.frontier_gamma * d)
                self.frontier_dist = d
            if not self.return_home:
                if self.explore_ratio >= self.goal:
                    reward += self.r_success
                    terminated = True
                    success = True
            else:
                if not self.returning and self.explore_ratio >= self.goal:
                    # 탐색 완료 → 귀환 단계 시작 (여기서는 끝나지 않음)
                    self.returning = True
                    reward += self.r_explore_done
                    self.prev_home_dist = self.home_dist[self.agent[1], self.agent[0]]
                elif self.returning:
                    # 출발점에 가까워지면 +, 멀어지면 - (출발점까지 최단 거리의 변화량)
                    d = self.home_dist[self.agent[1], self.agent[0]]
                    reward += self.r_home * (self.prev_home_dist - d)
                    self.prev_home_dist = d
                if self.returning and self.agent == self.start_pos:
                    reward += self.r_success
                    terminated = True
                    success = True

        truncated = (not terminated) and self.steps >= self.max_steps
        self.episode_reward += reward
        info = self._get_info()
        info.update(success=success, shot_down=shot_down)
        return self._get_obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------ 센서/관측
    def _reveal(self):
        """현재 위치에서 센서로 보이는 칸을 공개하고, 새로 드러난 탐색 대상 칸 수를 반환."""
        newly = 0
        visible = set(self._visible_cells(self.agent))
        for x, y in visible:
            if self.revealed[y, x]:
                continue
            self.revealed[y, x] = True
            if self.explorable[y, x]:
                newly += 1
        for i, e in enumerate(self.enemies):
            self.enemy_visible[i] = e.pos in visible
            if self.enemy_visible[i]:
                self.enemy_seen[i] = e.pos
                self.enemy_seen_facing[i] = e.facing
                self.enemy_seen_step[i] = self.steps
        return newly

    def _frontier_dist(self):
        """드론이 '아는 것'만으로 계산한, 가장 가까운 미탐색 경계까지 이동 거리 (프런티어 보상용).
        경계 = 이미 드러난 통과 가능 칸 중 상하좌우에 아직 안 드러난 칸이 붙어 있는 칸.
        이동은 드러난 통과 가능 칸으로만, 알고 있는 적 감시 구역 · 적 위치는 지나가지 않음 (실제 맵 정보는 쓰지 않음).
        닿을 수 있는 경계가 없으면(다 봤거나 남은 곳이 전부 위험) 0 → 더 끌어당기지 않음."""
        blocked = self._known_danger() | {self.enemies[i].pos for i in self.known_enemies}
        rev, grid, w, h = self.revealed, self.grid, self.width, self.height
        start = self.agent
        queue, seen = deque([(start, 0)]), {start}
        while queue:
            (x, y), d = queue.popleft()
            for dx, dy in ACTIONS.values():
                nx, ny = x + dx, y + dy
                if not (0 <= nx < w and 0 <= ny < h):
                    continue
                if not rev[ny, nx]:
                    return d          # (x, y)가 경계 칸
                if (nx, ny) not in seen and grid[ny, nx] in PASSABLE and (nx, ny) not in blocked:
                    seen.add((nx, ny))
                    queue.append(((nx, ny), d + 1))
        return 0

    def _frontier_step(self):
        """'경계로 한 걸음' 행동: _frontier_dist와 같은 규칙(드론이 아는 통과 가능 칸만, 알고 있는 감시 구역·적 회피)으로
        가장 가까운 탐색 경계(현재 칸 제외)까지 최단 경로를 찾아 첫 한 칸 방향을 돌려줌. 경계가 없으면 (0, 0) = 제자리.
        예측 방패(safety_shield=2)로 닿을 경계가 없으면 예측을 뺀 기본 방패 기준으로 한 번 더 찾음."""
        if not self.safety_shield:
            return self._frontier_step_with(self._known_danger() | {self.enemies[i].pos for i in self.known_enemies})
        if self.frontier_risk_cost and self.safety_shield == 1:
            return self._maybe_wait(self._risk_path_step(self._unsafe_cells()))
        step = self._frontier_step_with(self._unsafe_cells())
        if step == (0, 0) and self.safety_shield >= 2:
            step = self._frontier_step_with(self._unsafe_cells(predict=False))
        return step

    def _frontier_step_with(self, blocked):
        rev, grid, w, h = self.revealed, self.grid, self.width, self.height
        start = self.agent
        first = {start: None}                # 칸 → 그 칸으로 가는 최단 경로의 첫 걸음 방향
        queue = deque([start])
        while queue:
            x, y = queue.popleft()
            if (x, y) != start and any(0 <= x + dx < w and 0 <= y + dy < h and not rev[y + dy, x + dx]
                                       for dx, dy in ACTIONS.values()):
                return first[(x, y)]
            for dx, dy in ACTIONS.values():
                nx, ny = x + dx, y + dy
                if (0 <= nx < w and 0 <= ny < h and (nx, ny) not in first and rev[ny, nx]
                        and grid[ny, nx] in PASSABLE and (nx, ny) not in blocked):
                    first[(nx, ny)] = (dx, dy) if (x, y) == start else first[(x, y)]
                    queue.append((nx, ny))
        return (0, 0)

    def _maybe_wait(self, step):
        """(2026-12-01, risk_wait > 0) 다음 칸이 예측 위험 칸이고 지금 칸은 예측 위험 밖이면 최대 risk_wait 스텝까지 연달아
        제자리 (0, 0). 기다린 횟수를 다 쓰거나 위험이 사라지면 원래 걸음. risk_wait = 0이면 step 그대로."""
        if not self.risk_wait or step == (0, 0):
            self._risk_waits = 0
            return step
        risky = self._unsafe_cells(predict=True)
        if (self._move_result(*step) in risky and self.agent not in risky
                and self._risk_waits < self.risk_wait):
            self._risk_waits += 1
            self.risk_wait_steps += 1
            return (0, 0)
        self._risk_waits = 0
        return step

    def _risk_path_step(self, blocked, goal=None):
        """(2026-12-01, frontier_risk_cost > 0) 위험 비용 경로: blocked 칸은 막고, 예측 위험 칸(움직이는 적이 다음 스텝에
        볼 수 있는 칸)은 1칸당 1 + frontier_risk_cost 비용으로 다익스트라. goal이 없으면 비용이 가장 작은 탐색 경계(현재 칸 제외),
        있으면 goal까지. 첫 한 칸 방향을 돌려줌. 닿을 곳이 없으면 (0, 0) = 제자리."""
        import heapq
        risky = self._unsafe_cells(predict=True) - blocked
        k = float(self.frontier_risk_cost)
        # (2026-12-02) 2걸음 앞 위험 칸: risk_cost2 > 0일 때만. 0이면 빈 집합 → 기존과 같음
        risky2 = (self._risk2_cells() - blocked - risky) if self.risk_cost2 else set()
        k2 = float(self.risk_cost2)
        rev, grid, w, h = self.revealed, self.grid, self.width, self.height
        start = self.agent
        best = {start: 0.0}
        first = {start: None}
        heap = [(0.0, 0, start)]
        order = 1                          # 같은 비용이면 먼저 넣은 칸 먼저 (상하좌우 순서 유지)
        done = set()
        while heap:
            d, _, (x, y) = heapq.heappop(heap)
            if (x, y) in done:
                continue
            done.add((x, y))
            if (x, y) != start:
                if goal is None:
                    if any(0 <= x + dx < w and 0 <= y + dy < h and not rev[y + dy, x + dx]
                           for dx, dy in ACTIONS.values()):
                        return first[(x, y)]
                elif (x, y) == goal:
                    return first[(x, y)]
            for dx, dy in ACTIONS.values():
                nx, ny = x + dx, y + dy
                if (0 <= nx < w and 0 <= ny < h and rev[ny, nx] and grid[ny, nx] in PASSABLE
                        and (nx, ny) not in blocked and (nx, ny) not in done):
                    nd = d + 1.0 + (k if (nx, ny) in risky else (k2 if (nx, ny) in risky2 else 0.0))
                    if nd < best.get((nx, ny), float("inf")):
                        best[(nx, ny)] = nd
                        first[(nx, ny)] = (dx, dy) if (x, y) == start else first[(x, y)]
                        heapq.heappush(heap, (nd, order, (nx, ny)))
                        order += 1
        return (0, 0)

    def _home_step(self):
        """'출발점으로 한 걸음' 행동: '경계로 한 걸음'과 같은 위험 회피 규칙(드론이 아는 통과 가능 칸만, 아는 위험 칸 회피)으로
        출발점까지 최단 경로의 첫 한 칸. 위험을 피하는 경로가 없거나 이미 출발점이면 (0, 0) = 제자리."""
        if self.safety_shield:
            blocked = self._unsafe_cells()
        else:
            blocked = self._known_danger() | {self.enemies[i].pos for i in self.known_enemies}
        rev, grid, w, h = self.revealed, self.grid, self.width, self.height
        start, goal = self.agent, self.start_pos
        if start == goal:
            return (0, 0)
        if self.frontier_risk_cost and self.safety_shield == 1:
            return self._maybe_wait(self._risk_path_step(blocked, goal=goal))
        first = {start: None}
        queue = deque([start])
        while queue:
            x, y = queue.popleft()
            for dx, dy in ACTIONS.values():
                nx, ny = x + dx, y + dy
                if (0 <= nx < w and 0 <= ny < h and (nx, ny) not in first and rev[ny, nx]
                        and grid[ny, nx] in PASSABLE and (nx, ny) not in blocked):
                    first[(nx, ny)] = (dx, dy) if (x, y) == start else first[(x, y)]
                    if (nx, ny) == goal:
                        return first[(nx, ny)]
                    queue.append((nx, ny))
        return (0, 0)

    def _cached_view(self, pos, facing, view_range):
        key = (pos, facing, view_range)
        if key not in self._view_cache:
            self._view_cache[key] = self._view_from(pos, facing, view_range)
        return self._view_cache[key]

    def _believed_enemy_positions(self):
        """드론이 믿는 적 위치: 알고 있는 적은 지금 위치, 기억 중인 적은 마지막으로 본 위치. (번호, 위치) 목록"""
        return ([(i, self.enemies[i].pos) for i in self.known_enemies]
                + [(i, self.enemy_seen[i]) for i in self.remembered_enemies])

    def _unsafe_cells(self, predict=None):
        """드론이 아는 위험 칸: 알고 있는 적의 감시 구역 + 그 적의 위치와 옆 8칸(소음으로 들킴).
        predict(기본: 예측 방패일 때만)면 움직이는 적이 다음 스텝에 볼 수 있는 칸까지 포함."""
        if predict is None:
            predict = self.safety_shield >= 2
        cells = self._known_danger()
        for i, (ex, ey) in self._believed_enemy_positions():
            e = self.enemies[i]
            cells |= {(ex + ddx, ey + ddy) for ddx in (-1, 0, 1) for ddy in (-1, 0, 1)}
            if predict and e.dynamic:
                # 예측 방패: 움직이는 적은 다음 스텝에 돌거나 한 칸 움직일 수 있음 → 지금 위치와 상하좌우 한 칸에서
                # 네 방향으로 볼 수 있는 칸까지 위험으로 침 (적의 순찰 경로는 모르고, 위치만 앎)
                for q in [(ex, ey)] + [(ex + ddx, ey + ddy) for ddx, ddy in ACTIONS.values()]:
                    if self._in_bounds(*q) and self.grid[q[1], q[0]] in PASSABLE:
                        for facing in DIRECTIONS:
                            cells |= self._cached_view(q, facing, e.view_range)
        return cells

    def _move_result(self, dx, dy):
        """(dx, dy)로 움직였을 때 도착 칸 (벽·닫힌 문·적에 막히면 제자리)."""
        nx, ny = self.agent[0] + dx, self.agent[1] + dy
        if (not self._in_bounds(nx, ny) or self.grid[ny, nx] not in PASSABLE or (nx, ny) in self.enemy_pos):
            return self.agent
        return (nx, ny)

    def _hide_step(self):
        """(2026-12-02) '숨기' 행동: 드론이 아는 통과 가능 칸만으로(지금 위험 칸은 막음) 가장 가까운 '숨을 칸'까지 첫 한 칸.
        숨을 칸 = 아는 움직이는 적이 두 걸음 안에 볼 수 없는 칸(한 칸 예측 위험·2걸음 위험 밖). 그런 칸이 없으면 다음 스텝
        예측 위험 밖 칸. 지금 칸이 이미 숨을 칸이면 제자리 (0, 0). 닿을 곳이 없어도 제자리."""
        blocked = self._unsafe_cells(predict=False) if self.safety_shield else (
            self._known_danger() | {self.enemies[i].pos for i in self.known_enemies})
        risky = self._unsafe_cells(predict=True)
        for avoid in (risky | self._risk2_cells(), risky):
            if self.agent not in avoid:
                return (0, 0)
            step = self._bfs_first_step(lambda c, a=avoid: c not in a, blocked)
            if step is not None:
                return step
        return (0, 0)

    def _bfs_first_step(self, is_goal, blocked):
        """드론이 아는 통과 가능 칸(blocked 제외)으로 is_goal을 만족하는 가장 가까운 칸(현재 칸 제외)까지 최단 경로의 첫 한 칸.
        없으면 None."""
        rev, grid, w, h = self.revealed, self.grid, self.width, self.height
        start = self.agent
        first = {start: None}
        queue = deque([start])
        while queue:
            x, y = queue.popleft()
            for dx, dy in ACTIONS.values():
                nx, ny = x + dx, y + dy
                if (0 <= nx < w and 0 <= ny < h and (nx, ny) not in first and rev[ny, nx]
                        and grid[ny, nx] in PASSABLE and (nx, ny) not in blocked):
                    first[(nx, ny)] = (dx, dy) if (x, y) == start else first[(x, y)]
                    if is_goal((nx, ny)):
                        return first[(nx, ny)]
                    queue.append((nx, ny))
        return None

    def _risk2_cells(self):
        """(2026-12-02) 2걸음 앞 위험 칸: 드론이 아는(보이는·기억 중인) 움직이는 적이 지금 위치에서 두 칸 안(통과 가능 칸만)으로
        움직인 뒤 네 방향으로 볼 수 있는 칸. 한 칸 예측(_unsafe_cells(predict=True))을 넓힌 것."""
        cells = set()
        for i, (ex, ey) in self._believed_enemy_positions():
            if not self.enemies[i].dynamic:
                continue
            reach = {(ex, ey)}
            edge = [(ex, ey)]
            for _ in range(2):
                nxt = []
                for x, y in edge:
                    for ddx, ddy in ACTIONS.values():
                        q = (x + ddx, y + ddy)
                        if q not in reach and self._in_bounds(*q) and self.grid[q[1], q[0]] in PASSABLE:
                            reach.add(q)
                            nxt.append(q)
                edge = nxt
            for q in reach:
                for facing in DIRECTIONS:
                    cells |= self._cached_view(q, facing, self.enemies[i].view_range)
        return cells

    def _escape(self, dx, dy):
        """똑똑한 탈출: 후보(원래 행동, 제자리, 상하좌우) 중 (다음 스텝 예측 위험 밖, 지금 위험 밖, 가장 가까운 적과의 거리)가
        가장 큰 칸으로. 원래 행동이 최선과 같으면 그대로."""
        unsafe, predicted = self._unsafe_cells(predict=False), self._unsafe_cells(predict=True)
        enemies = [p for _, p in self._believed_enemy_positions()]

        def score(move):
            x, y = self._move_result(*move)
            far = min((abs(x - ex) + abs(y - ey) for ex, ey in enemies), default=0)
            return ((x, y) not in predicted, (x, y) not in unsafe, far)

        best = max([(0, 0)] + list(ACTIONS.values()), key=score)
        if score((dx, dy)) >= score(best):
            return dx, dy
        self.shield_uses += 1
        return best

    def _shield(self, dx, dy):
        """안전 방패: 도착 칸이 아는 위험 칸이면 안전한 대안(제자리 → 상하좌우 순)으로 바꿈.
        smart_escape면 드론이 아는 감시 구역 안에 있을 때(들킨 직후) _escape로 피함."""
        if self.smart_escape and self.agent in self._known_danger():
            return self._escape(dx, dy)
        unsafe = self._unsafe_cells()
        if self._move_result(dx, dy) not in unsafe:
            return dx, dy
        for alt in [(0, 0)] + list(ACTIONS.values()):
            if self._move_result(*alt) not in unsafe:
                self.shield_uses += 1
                return alt
        return dx, dy

    def _frontier_mask(self):
        """탐색 경계 칸 지도 (관측용): 드러난 통과 가능 칸 중 상하좌우에 아직 안 드러난 칸이 붙은 칸 = True.
        _frontier_dist와 같은 경계 정의. 맵 바깥은 '안 드러난 칸'으로 치지 않음."""
        unknown = np.pad(~self.revealed, 1, constant_values=False)
        near_unknown = unknown[:-2, 1:-1] | unknown[2:, 1:-1] | unknown[1:-1, :-2] | unknown[1:-1, 2:]
        return self.revealed & np.isin(self.grid, PASSABLE) & near_unknown

    @property
    def remembered_enemies(self):
        """기억 중인 움직이는 적: 지금은 안 보이지만 enemy_memory 스텝 안에 본 적 (마지막 본 위치·방향으로 추정)."""
        if not self.enemy_memory:
            return set()
        return {i for i, e in enumerate(self.enemies)
                if e.dynamic and not self.enemy_visible[i] and self.enemy_seen_step[i] is not None
                and self.steps - self.enemy_seen_step[i] <= self.enemy_memory}

    @property
    def known_enemies(self):
        """감시 구역을 알고 있는 적의 번호: 고정형은 한 번 보면 계속, 움직이는 적은 지금 보이는 동안만."""
        return {i for i, e in enumerate(self.enemies)
                if (self.enemy_visible[i] if e.dynamic else self.enemy_seen[i] is not None)}

    @property
    def explore_ratio(self):
        return float((self.revealed & self.explorable).sum()) / self.n_explorable

    def _get_obs(self):
        obs = np.zeros((self.n_channels, self.height, self.width), dtype=np.float32)
        rev = self.revealed
        obs[CH_WALL] = rev & (self.grid == WALL)
        obs[CH_FREE] = rev & np.isin(self.grid, (EMPTY, DOOR_OPEN, WINDOW_OPEN))
        obs[CH_DOOR_CLOSED] = rev & np.isin(self.grid, (DOOR_CLOSED, WINDOW_CLOSED))
        obs[CH_GAP] = rev & (self.grid == GAP)
        obs[CH_VISITED] = np.minimum(self.visit_count, VISIT_CAP) / VISIT_CAP
        obs[CH_AGENT, self.agent[1], self.agent[0]] = 1.0
        for seen in self.enemy_seen:
            if seen is not None:
                obs[CH_ENEMY, seen[1], seen[0]] = 1.0
        for x, y in self._known_danger():
            obs[CH_DANGER, y, x] = 1.0
        if self.start_outside:
            obs[CH_OUTSIDE] = rev & (self.grid == OUTSIDE)
            obs[CH_HOME, self.start_pos[1], self.start_pos[0]] = 1.0
            obs[CH_RETURNING] = 1.0 if self.returning else 0.0
        if self.frontier_obs:
            obs[self.ch_frontier] = self._frontier_mask()
        if self.predict_obs:
            for x, y in self._unsafe_cells(predict=True):
                if self._in_bounds(x, y):
                    obs[self.ch_predict, y, x] = 1.0
        if self.obs_mode == "ego":
            obs = self._to_egocentric(obs)
        if self.obs_uint8:
            return np.rint(obs * 255).astype(np.uint8)
        return obs

    def _to_egocentric(self, obs):
        """드론 위치가 정중앙(H-1, W-1)에 오도록 지도를 옮긴다. 맵 바깥은 0(모름)으로 채운다.
        새 건물에서도 '내 오른쪽 두 칸에 문' 같은 상대적 패턴이 같은 자리에 나타나 일반화에 유리하다."""
        ego = np.zeros((self.n_channels, 2 * self.height - 1, 2 * self.width - 1), dtype=np.float32)
        ax, ay = self.agent
        oy, ox = self.height - 1 - ay, self.width - 1 - ax
        ego[:, oy:oy + self.height, ox:ox + self.width] = obs
        return ego

    def _get_info(self):
        return {
            "explore_ratio": self.explore_ratio,
            "steps": self.steps,
            "collisions": self.collisions,
            "frontier_moves": self.frontier_moves,
            "cautious_moves": self.cautious_moves,
            "wait_moves": self.wait_moves,
            "home_moves": self.home_moves,
            "shield_uses": self.shield_uses,
            "gaps_used": len(self.gaps_used),
            "detections": self.detections,
            "spotted": self.spotted,
            "returning": self.returning,
        }

    # ------------------------------------------------------------------ 렌더링
    def render(self):
        if self.render_mode == "ansi":
            return self._render_text()

    def _render_text(self):
        chars = {EMPTY: ".", WALL: "#", DOOR_OPEN: "O", DOOR_CLOSED: "C", GAP: "G",
                 OUTSIDE: ",", WINDOW_OPEN: "W", WINDOW_CLOSED: "X"}
        known_danger = self._known_danger()
        lines = []
        for y in range(self.height):
            row = ""
            for x in range(self.width):
                if (x, y) == self.agent:
                    row += "D"  # Drone
                elif (x, y) in self.enemy_pos:
                    row += "H"  # Hostile
                elif not self.revealed[y, x]:
                    row += " "
                elif (x, y) in known_danger:
                    row += "!"
                else:
                    row += chars[int(self.grid[y, x])]
            lines.append(row)
        phase = " 귀환 중" if self.return_home and self.returning else ""
        lines.append(f"step={self.steps} explore={self.explore_ratio:.0%}{phase}")
        return "\n".join(lines)

    def _known_danger(self):
        cells = set()
        for i in self.known_enemies:
            cells |= self.enemy_views[i]
        for i in self.remembered_enemies:
            cells |= self._cached_view(self.enemy_seen[i], self.enemy_seen_facing[i], self.enemies[i].view_range)
        return cells
