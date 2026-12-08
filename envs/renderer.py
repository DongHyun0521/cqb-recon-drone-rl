"""Pygame 전술 HUD 렌더러.

왼쪽: 맵 (드론 시점 = 전장의 안개 / 전체 시점 전환 가능)
오른쪽: 상태 패널 (스텝, 탐색률, 누적 보상, 결과)
"""

import os

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

from envs.maps import (  # noqa: E402
    DIRECTIONS, DOOR_CLOSED, DOOR_OPEN, EMPTY, GAP, OUTSIDE, WALL, WINDOW_CLOSED, WINDOW_OPEN,
)

CELL = 48
PANEL_W = 280

C_BG = (18, 20, 24)
C_FOG = (32, 36, 42)
C_GRID = (48, 53, 61)
C_TILE = {
    EMPTY: (214, 218, 224),
    WALL: (70, 76, 86),
    DOOR_OPEN: (176, 122, 60),
    DOOR_CLOSED: (110, 46, 31),
    GAP: (43, 179, 163),
    OUTSIDE: (96, 128, 96),       # 실외: 어두운 초록
    WINDOW_OPEN: (150, 210, 240),  # 열린 창문: 밝은 하늘색
    WINDOW_CLOSED: (45, 70, 110),  # 닫힌 창문: 어두운 남색
}
C_HOME = (255, 210, 60)
C_VISITED = (178, 202, 230)
C_DANGER = (230, 60, 60)
C_DRONE = (40, 110, 240)
C_ENEMY = (215, 40, 40)
C_TRAIL = (40, 110, 240)
C_SENSOR = (90, 160, 255)
C_TEXT = (230, 233, 238)
C_DIM = (140, 147, 158)
C_OK = (70, 200, 120)
C_BAD = (235, 80, 80)
C_WARN = (240, 180, 60)


def _font(size, bold=False):
    for name in ("malgungothic", "applegothic", "nanumgothic"):
        path = pygame.font.match_font(name, bold=bold)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.SysFont(None, size, bold=bold)


class Renderer:
    def __init__(self, env, mode="human", fps=8):
        self.env = env
        self.mode = mode
        self.fps = fps
        self.fog = True          # True: 드론 시점(안개), False: 전체 시점
        self.title = ""
        pygame.init()
        self.map_w, self.map_h = env.width * CELL, env.height * CELL
        size = (self.map_w + PANEL_W, max(self.map_h, 420))
        if mode == "human":
            pygame.display.set_caption("CQB 정찰 드론 시뮬레이션")
            self.screen = pygame.display.set_mode(size)
        else:
            self.screen = pygame.Surface(size)
        self.clock = pygame.time.Clock()
        self.f_big, self.f_mid, self.f_small = _font(22, True), _font(17), _font(14)

    # ------------------------------------------------------------------ 그리기
    def draw(self):
        env = self.env
        self.screen.fill(C_BG)
        overlay = pygame.Surface((self.map_w, self.map_h), pygame.SRCALPHA)
        known_danger = env._known_danger()

        for y in range(env.height):
            for x in range(env.width):
                rect = pygame.Rect(x * CELL, y * CELL, CELL, CELL)
                tile = int(env.grid[y, x])
                seen = env.revealed[y, x]
                if self.fog and not seen:
                    pygame.draw.rect(self.screen, C_FOG, rect)
                else:
                    color = C_VISITED if (env.visited[y, x] and tile == EMPTY) else C_TILE[tile]
                    if not seen:  # 전체 시점에서 아직 못 본 칸은 어둡게
                        color = tuple(int(c * 0.45) for c in color)
                    pygame.draw.rect(self.screen, color, rect)
                    if tile == GAP:
                        pygame.draw.line(self.screen, C_BG, rect.topleft, rect.bottomright, 2)
                        pygame.draw.line(self.screen, C_BG, rect.topright, rect.bottomleft, 2)
                    elif tile in (WINDOW_OPEN, WINDOW_CLOSED):   # 창틀
                        pygame.draw.rect(self.screen, C_BG, rect.inflate(-CELL // 3, -CELL // 3), 2)
                pygame.draw.rect(self.screen, C_GRID, rect, 1)
                if getattr(env, "return_home", False) and (x, y) == env.start_pos:   # 출발점 = 귀환 목표
                    pygame.draw.rect(self.screen, C_HOME, rect.inflate(-6, -6), 3)

                # 적 감시 구역: 드론이 아는 구역은 진하게, (전체 시점) 모르는 구역은 옅게
                if (x, y) in known_danger:
                    pygame.draw.rect(overlay, (*C_DANGER, 110), rect)
                elif not self.fog and (x, y) in env.danger:
                    pygame.draw.rect(overlay, (*C_DANGER, 45), rect)

        # 순찰 경로 (전체 시점에서만)
        if not self.fog:
            for px_, py_ in env.path_cells:
                cx, cy = px_ * CELL + CELL // 2, py_ * CELL + CELL // 2
                pygame.draw.circle(overlay, (*C_ENEMY, 120), (cx, cy), 5)

        # 센서 시야: 반경 사각형 전체가 아니라 '지금 실제로 보이는 칸'만 칠하고, 그 경계에만 테두리
        ax, ay = env.agent
        visible = set(env._visible_cells(env.agent))
        for vx, vy in visible:
            pygame.draw.rect(overlay, (*C_SENSOR, 45), pygame.Rect(vx * CELL, vy * CELL, CELL, CELL))
        for vx, vy in visible:
            x0, y0, x1, y1 = vx * CELL, vy * CELL, (vx + 1) * CELL, (vy + 1) * CELL
            for (nx, ny), start, end in (((vx, vy - 1), (x0, y0), (x1, y0)), ((vx + 1, vy), (x1, y0), (x1, y1)),
                                         ((vx, vy + 1), (x0, y1), (x1, y1)), ((vx - 1, vy), (x0, y0), (x0, y1))):
                if (nx, ny) not in visible:
                    pygame.draw.line(overlay, (*C_SENSOR, 200), start, end, 2)
        self.screen.blit(overlay, (0, 0))

        # 이동 궤적
        if len(self.trail) > 1:
            pts = [(px * CELL + CELL // 2, py * CELL + CELL // 2) for px, py in self.trail]
            pygame.draw.lines(self.screen, C_TRAIL, False, pts, 3)

        # 적 (드론 시점에서는 발견한 적만)
        known_set = env.known_enemies
        for i, enemy in enumerate(env.enemies):
            known = i in known_set
            if self.fog and not known:
                continue
            self._draw_enemy(enemy, faded=not known)
            if getattr(env, "shot_delay", False) and env.aiming[i]:   # 드론을 발견해 조준 중인 적
                ex, ey = enemy.pos
                pygame.draw.circle(self.screen, C_BAD, (ex * CELL + CELL // 2, ey * CELL + CELL // 2),
                                   CELL // 2 - 1, 3)

        # 드론
        cx, cy = ax * CELL + CELL // 2, ay * CELL + CELL // 2
        pygame.draw.circle(self.screen, (255, 255, 255), (cx, cy), CELL // 3 + 2)
        pygame.draw.circle(self.screen, C_DRONE, (cx, cy), CELL // 3)
        for ox, oy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):  # 프로펠러
            pygame.draw.circle(self.screen, (255, 255, 255), (cx + ox * CELL // 4, cy + oy * CELL // 4), 4)

        self._draw_panel()

    def _draw_enemy(self, enemy, faded):
        ex, ey = enemy.pos
        fx, fy = DIRECTIONS[enemy.facing]
        cx, cy = ex * CELL + CELL // 2, ey * CELL + CELL // 2
        h = CELL // 2 - 6
        tip = (cx + fx * h, cy + fy * h)
        left = (cx - fx * h // 2 + fy * h, cy - fy * h // 2 - fx * h)
        right = (cx - fx * h // 2 - fy * h, cy - fy * h // 2 + fx * h)
        color = tuple(int(c * 0.5) for c in C_ENEMY) if faded else C_ENEMY
        pygame.draw.polygon(self.screen, color, (tip, left, right))
        pygame.draw.polygon(self.screen, (255, 255, 255), (tip, left, right), 2)
        if getattr(enemy, "alerted", False):   # 소음을 들어 다음 스텝에 돌아볼 적
            pygame.draw.circle(self.screen, C_WARN, (cx, cy), CELL // 2 - 2, 3)

    def _draw_panel(self):
        env = self.env
        x0, y = self.map_w + 20, 18

        def text(s, font, color=C_TEXT, dy=None):
            nonlocal y
            surf = font.render(s, True, color)
            self.screen.blit(surf, (x0, y))
            y += dy if dy is not None else surf.get_height() + 6

        text("CQB 정찰 드론", self.f_big)
        if self.title:
            text(self.title, self.f_small, C_DIM)
        y += 8
        text(f"에피소드  {self.episode}", self.f_mid)
        text(f"스텝      {env.steps} / {env.max_steps}", self.f_mid)
        text(f"누적 보상  {env.episode_reward:+.2f}", self.f_mid)
        text(f"충돌      {env.collisions}회", self.f_mid)
        text(f"우회 틈 사용 {len(env.gaps_used)}개", self.f_mid)

        # 탐색률 막대
        y += 6
        ratio = env.explore_ratio
        text(f"탐색률  {ratio:.0%}  (목표 {env.goal:.0%})", self.f_mid)
        bar = pygame.Rect(x0, y, PANEL_W - 40, 14)
        pygame.draw.rect(self.screen, C_GRID, bar, border_radius=4)
        fill = bar.copy()
        fill.width = int(bar.width * ratio)
        pygame.draw.rect(self.screen, C_OK if ratio >= env.goal else C_SENSOR, fill, border_radius=4)
        tx = bar.x + int(bar.width * min(1.0, env.goal))
        pygame.draw.line(self.screen, C_TEXT, (tx, bar.y - 3), (tx, bar.bottom + 3), 2)
        y += 28

        status, color = {
            "success": ("임무 성공", C_OK),
            "shot_down": ("격추됨", C_BAD),
            "timeout": ("시간 초과", C_WARN),
        }.get(self.status, ("귀환 중", C_HOME) if getattr(env, "returning", False) else ("탐색 중", C_DIM))
        text(status, self.f_big, color)

        y = self.screen.get_height() - 4 * 20 - 10
        for line in ("[Space] 일시정지   [F] 시점 전환",
                     "[+/-] 속도   [R] 다시 시작",
                     "[Esc] 종료",
                     "보기: " + ("드론 시점(안개)" if self.fog else "전체 시점")):
            text(line, self.f_small, C_DIM, dy=20)

    # ------------------------------------------------------------------ 상태
    def reset_episode(self, episode):
        self.episode = episode
        self.trail = [self.env.agent]
        self.status = ""

    def record_step(self, terminated, truncated, info):
        self.trail.append(self.env.agent)
        if info.get("success"):
            self.status = "success"
        elif info.get("shot_down"):
            self.status = "shot_down"
        elif truncated:
            self.status = "timeout"

    def frame(self):
        self.draw()
        if self.mode == "human":
            pygame.display.flip()
            self.clock.tick(self.fps)
            return None
        return np.transpose(pygame.surfarray.array3d(self.screen), (1, 0, 2))

    def close(self):
        pygame.quit()
