import pygame
import numpy as np
import math
from typing import Tuple, List, Optional, Dict, Any
import os

os.environ['SDL_VIDEODRIVER'] = 'dummy'


class PygameRenderer:

    COLORS = {
        "white": (255, 255, 255),
        "black": (0, 0, 0),
        "light_gray": (245, 247, 250),
        "dark_gray": (50, 55, 65),
        "asphalt": (35, 40, 48),
        "asphalt_light": (55, 60, 68),

        "wall": (70, 75, 85),
        "wall_highlight": (90, 95, 105),
        "hole": (15, 18, 25),
        "hole_glow": (40, 45, 60),
        "ice": (210, 235, 255),
        "ice_shine": (230, 250, 255),
        "cliff": (139, 90, 43),
        "cliff_dark": (100, 65, 30),
        "grid_line": (180, 185, 195),

        "agent_blue": (41, 128, 185),
        "agent_blue_light": (52, 152, 219),
        "agent_blue_glow": (100, 180, 240),
        "agent_yellow": (241, 196, 15),
        "agent_yellow_light": (255, 220, 80),
        "agent_red": (192, 57, 43),
        "agent_red_light": (231, 76, 60),
        "taxi_yellow": (255, 193, 7),
        "taxi_orange": (255, 152, 0),

        "goal_green": (39, 174, 96),
        "goal_green_light": (46, 204, 113),
        "reward_gold": (255, 193, 7),
        "reward_gold_shine": (255, 235, 150),

        "depot_red": (255, 82, 82),
        "depot_green": (105, 240, 174),
        "depot_blue": (68, 138, 255),
        "depot_yellow": (255, 234, 0),

        "passenger": (33, 150, 243),
        "passenger_glow": (100, 181, 246),
        "destination": (156, 39, 176),

        "paddle": (255, 255, 255),
        "paddle_glow": (100, 200, 255),
        "fruit": (244, 67, 54),
        "fruit_shine": (255, 138, 128),
        "arcade_bg": (8, 12, 25),
        "arcade_border": (0, 188, 212),
        "neon_green": (0, 255, 136),
        "neon_pink": (255, 0, 128),

        "track_surface": (60, 65, 75),
        "track_border": (255, 255, 255),
        "start_green": (0, 230, 118),
        "finish_red": (255, 82, 82),
        "velocity_arrow": (255, 193, 7),

        "portal_blue": (0, 150, 255),
        "portal_blue_glow": (100, 200, 255),
        "portal_orange": (255, 140, 0),
        "portal_orange_glow": (255, 200, 100),

        "spooky_bg": (30, 32, 40),
        "survivor_green": (50, 205, 50),
        "survivor_glow": (144, 238, 144),
        "phantom_red": (220, 20, 60),
        "phantom_glow": (255, 100, 100),
        "escape_gold": (255, 215, 0),
        "escape_gold_glow": (255, 255, 150),
    }

    def __init__(self):
        pygame.init()
        pygame.font.init()

        try:
            self.font_tiny = pygame.font.SysFont('Helvetica', 11)
            self.font_small = pygame.font.SysFont('Helvetica', 14)
            self.font_medium = pygame.font.SysFont('Helvetica', 20, bold=True)
            self.font_large = pygame.font.SysFont('Helvetica', 28, bold=True)
            self.font_title = pygame.font.SysFont('Helvetica', 36, bold=True)
        except:
            self.font_tiny = pygame.font.Font(None, 14)
            self.font_small = pygame.font.Font(None, 18)
            self.font_medium = pygame.font.Font(None, 26)
            self.font_large = pygame.font.Font(None, 36)
            self.font_title = pygame.font.Font(None, 44)

    def surface_to_image(self, surface: pygame.Surface) -> np.ndarray:
        pixels = pygame.surfarray.array3d(surface)
        pixels = np.transpose(pixels, (1, 0, 2))
        return pixels

    def _add_watermark(self, surface: pygame.Surface, text: str = "PYGAME"):
        watermark = self.font_tiny.render(f"⚡ {text}", True, (80, 85, 95))
        surface.blit(watermark, (8, surface.get_height() - 16))

    def _draw_glow_circle(self, surface: pygame.Surface, center: Tuple[int, int],
                          radius: int, color: Tuple[int, int, int], glow_color: Tuple[int, int, int]):
        for i in range(3, 0, -1):
            alpha = 50 // i
            glow_surface = pygame.Surface((radius * 3, radius * 3), pygame.SRCALPHA)
            pygame.draw.circle(glow_surface, (*glow_color, alpha),
                             (radius * 1.5, radius * 1.5), radius + i * 2)
            surface.blit(glow_surface, (center[0] - radius * 1.5, center[1] - radius * 1.5))

        pygame.draw.circle(surface, color, center, radius)
        pygame.draw.circle(surface, glow_color, (center[0] - radius // 4, center[1] - radius // 4), radius // 4)

    def _draw_rounded_rect(self, surface: pygame.Surface, rect: pygame.Rect,
                          color: Tuple[int, int, int], radius: int = 10, border: int = 0,
                          border_color: Tuple[int, int, int] = None):
        pygame.draw.rect(surface, color, rect, border_radius=radius)
        if border > 0 and border_color:
            pygame.draw.rect(surface, border_color, rect, border, border_radius=radius)


    def draw_grid_world(
        self,
        agent_pos: Tuple[int, int],
        grid_size: Tuple[int, int] = (5, 5),
        walls: List[Tuple[int, int]] = None,
        holes: List[Tuple[int, int]] = None,
        goal: Tuple[int, int] = None,
        cell_size: int = 80,
        value_map: Optional[np.ndarray] = None,
        policy_map: Optional[np.ndarray] = None,
        show_values: bool = False,
        show_policy: bool = False,
        style: str = "classic",
    ) -> np.ndarray:
        walls = walls or []
        holes = holes or []
        rows, cols = grid_size

        padding = 25
        width = cols * cell_size + 2 * padding
        height = rows * cell_size + 2 * padding + 20

        surface = pygame.Surface((width, height))

        if style == "frozen":
            surface.fill(self.COLORS["ice"])
            for i in range(0, width, 40):
                pygame.draw.line(surface, self.COLORS["ice_shine"], (i, 0), (i + 30, height), 1)
        elif style == "cliff":
            surface.fill(self.COLORS["light_gray"])
        else:
            surface.fill(self.COLORS["white"])

        for row in range(rows):
            for col in range(cols):
                x = padding + col * cell_size
                y = padding + row * cell_size
                rect = pygame.Rect(x + 2, y + 2, cell_size - 4, cell_size - 4)

                cell_color = None
                gradient_color = None

                if (row, col) in walls:
                    cell_color = self.COLORS["wall"]
                    gradient_color = self.COLORS["wall_highlight"]
                elif (row, col) in holes:
                    cell_color = self.COLORS["hole"]
                    gradient_color = self.COLORS["hole_glow"]
                elif goal and (row, col) == goal:
                    cell_color = self.COLORS["goal_green"]
                    gradient_color = self.COLORS["goal_green_light"]
                elif style == "cliff" and row == rows - 1 and 0 < col < cols - 1:
                    cell_color = self.COLORS["cliff"]
                    gradient_color = self.COLORS["cliff_dark"]

                if value_map is not None and cell_color is None:
                    try:
                        value = value_map[row, col] if isinstance(value_map, np.ndarray) else value_map[row][col]
                        intensity = min(1.0, max(-1.0, float(value)))
                        if intensity >= 0:
                            r = int(220 - intensity * 80)
                            g = int(255 - intensity * 30)
                            b = int(220 - intensity * 80)
                        else:
                            r = int(255 + intensity * 30)
                            g = int(220 + intensity * 80)
                            b = int(220 + intensity * 80)
                        cell_color = (r, g, b)
                    except (IndexError, TypeError):
                        pass

                if cell_color:
                    self._draw_rounded_rect(surface, rect, cell_color, radius=8)
                    if gradient_color:
                        highlight_rect = pygame.Rect(x + 4, y + 4, cell_size - 12, 8)
                        pygame.draw.rect(surface, gradient_color, highlight_rect, border_radius=4)
                else:
                    self._draw_rounded_rect(surface, rect, self.COLORS["white"], radius=6,
                                           border=2, border_color=self.COLORS["grid_line"])

                if show_values and value_map is not None:
                    try:
                        value = value_map[row, col] if isinstance(value_map, np.ndarray) else value_map[row][col]
                        text = f"{value:.2f}"
                        text_surface = self.font_small.render(text, True, self.COLORS["dark_gray"])
                        text_rect = text_surface.get_rect(center=(x + cell_size // 2, y + cell_size // 2))
                        surface.blit(text_surface, text_rect)
                    except (IndexError, TypeError):
                        pass

                if show_policy and policy_map is not None:
                    try:
                        action = policy_map[row, col] if isinstance(policy_map, np.ndarray) else policy_map[row][col]
                        self._draw_arrow(surface, x + cell_size // 2, y + cell_size // 2,
                                        int(action), cell_size // 3, self.COLORS["agent_blue"])
                    except (IndexError, TypeError):
                        pass

        if goal and goal not in walls and goal not in holes:
            gx = padding + goal[1] * cell_size + cell_size // 2
            gy = padding + goal[0] * cell_size + cell_size // 2
            self._draw_star(surface, gx, gy, cell_size // 3,
                           self.COLORS["reward_gold"], self.COLORS["reward_gold_shine"])

        ax = padding + agent_pos[1] * cell_size + cell_size // 2
        ay = padding + agent_pos[0] * cell_size + cell_size // 2
        agent_radius = cell_size // 3

        self._draw_glow_circle(surface, (ax, ay), agent_radius,
                              self.COLORS["agent_blue"], self.COLORS["agent_blue_glow"])

        if style in ["classic", "frozen", "cliff"]:
            start_pos = (0, 0) if style != "cliff" else (rows - 1, 0)
            sx = padding + start_pos[1] * cell_size + 8
            sy = padding + start_pos[0] * cell_size + 8
            s_text = self.font_small.render("S", True, self.COLORS["dark_gray"])
            surface.blit(s_text, (sx, sy))

        self._add_watermark(surface, "PYGAME GRID")

        return self.surface_to_image(surface)


    def draw_portal_grid(
        self,
        agent_pos: Tuple[int, int],
        grid_size: Tuple[int, int] = (5, 5),
        walls: List[Tuple[int, int]] = None,
        goal: Tuple[int, int] = None,
        portal_entrance: Tuple[int, int] = (1, 1),
        portal_exit: Tuple[int, int] = (3, 3),
        cell_size: int = 80,
    ) -> np.ndarray:
        walls = walls or []
        rows, cols = grid_size

        padding = 25
        width = cols * cell_size + 2 * padding
        height = rows * cell_size + 2 * padding + 20

        surface = pygame.Surface((width, height))
        surface.fill(self.COLORS["light_gray"])

        for row in range(rows):
            for col in range(cols):
                x = padding + col * cell_size
                y = padding + row * cell_size
                rect = pygame.Rect(x + 2, y + 2, cell_size - 4, cell_size - 4)

                if (row, col) in walls:
                    self._draw_rounded_rect(surface, rect, self.COLORS["wall"], radius=8)
                elif goal and (row, col) == goal:
                    self._draw_rounded_rect(surface, rect, self.COLORS["goal_green"], radius=8)
                    self._draw_rounded_rect(surface, rect, self.COLORS["goal_green_light"], radius=8, border=3, border_color=self.COLORS["goal_green_light"])
                else:
                    self._draw_rounded_rect(surface, rect, self.COLORS["white"], radius=6,
                                           border=2, border_color=self.COLORS["grid_line"])

        blue_x = padding + portal_entrance[1] * cell_size + cell_size // 2
        blue_y = padding + portal_entrance[0] * cell_size + cell_size // 2
        self._draw_portal_ring(surface, blue_x, blue_y, cell_size // 3,
                               self.COLORS["portal_blue"], self.COLORS["portal_blue_glow"], "IN")

        orange_x = padding + portal_exit[1] * cell_size + cell_size // 2
        orange_y = padding + portal_exit[0] * cell_size + cell_size // 2
        self._draw_portal_ring(surface, orange_x, orange_y, cell_size // 3,
                               self.COLORS["portal_orange"], self.COLORS["portal_orange_glow"], "OUT")

        ax = padding + agent_pos[1] * cell_size + cell_size // 2
        ay = padding + agent_pos[0] * cell_size + cell_size // 2
        agent_radius = cell_size // 4

        self._draw_glow_circle(surface, (ax, ay), agent_radius,
                              self.COLORS["agent_blue"], self.COLORS["agent_blue_glow"])

        s_text = self.font_small.render("S", True, self.COLORS["dark_gray"])
        surface.blit(s_text, (padding + 8, padding + 8))

        self._add_watermark(surface, "PYGAME PORTAL")

        return self.surface_to_image(surface)

    def _draw_portal_ring(self, surface: pygame.Surface, cx: int, cy: int,
                          radius: int, color: Tuple[int, int, int],
                          glow_color: Tuple[int, int, int], label: str):
        for i in range(5, 0, -1):
            alpha = 40 // i
            glow_surface = pygame.Surface((radius * 4, radius * 4), pygame.SRCALPHA)
            pygame.draw.circle(glow_surface, (*glow_color, alpha),
                             (radius * 2, radius * 2), radius + i * 4)
            surface.blit(glow_surface, (cx - radius * 2, cy - radius * 2))

        for i in range(3):
            ring_radius = radius - i * 5
            if ring_radius > 0:
                thickness = max(3, 6 - i * 2)
                pygame.draw.circle(surface, color, (cx, cy), ring_radius, thickness)

        pygame.draw.circle(surface, glow_color, (cx, cy), radius // 3)

        label_text = self.font_tiny.render(label, True, self.COLORS["white"])
        label_rect = label_text.get_rect(center=(cx, cy))
        surface.blit(label_text, label_rect)


    def draw_escape(
        self,
        agent_pos: Tuple[int, int],
        phantom_pos: Tuple[int, int],
        goal_pos: Tuple[int, int],
        grid_size: Tuple[int, int] = (4, 4),
        cell_size: int = 90,
    ) -> np.ndarray:
        rows, cols = grid_size

        padding = 25
        width = cols * cell_size + 2 * padding
        height = rows * cell_size + 2 * padding + 25

        surface = pygame.Surface((width, height))
        surface.fill(self.COLORS["spooky_bg"])

        for i in range(0, width, 20):
            alpha = 15 + (i % 30)
            pygame.draw.line(surface, (40 + alpha, 42 + alpha, 50 + alpha),
                           (i, 0), (i + 10, height), 1)

        for row in range(rows):
            for col in range(cols):
                x = padding + col * cell_size
                y = padding + row * cell_size
                rect = pygame.Rect(x + 3, y + 3, cell_size - 6, cell_size - 6)

                pygame.draw.rect(surface, (45, 48, 58), rect, border_radius=6)
                pygame.draw.rect(surface, (60, 65, 75), rect, 2, border_radius=6)

        gx = padding + goal_pos[1] * cell_size + cell_size // 2
        gy = padding + goal_pos[0] * cell_size + cell_size // 2
        self._draw_star(surface, gx, gy, cell_size // 3,
                       self.COLORS["escape_gold"], self.COLORS["escape_gold_glow"])

        exit_text = self.font_tiny.render("EXIT", True, self.COLORS["escape_gold"])
        exit_rect = exit_text.get_rect(center=(gx, gy + cell_size // 3 + 8))
        surface.blit(exit_text, exit_rect)

        px = padding + phantom_pos[1] * cell_size + cell_size // 2
        py = padding + phantom_pos[0] * cell_size + cell_size // 2
        self._draw_phantom(surface, px, py, cell_size // 3)

        ax = padding + agent_pos[1] * cell_size + cell_size // 2
        ay = padding + agent_pos[0] * cell_size + cell_size // 2
        agent_radius = cell_size // 4

        self._draw_glow_circle(surface, (ax, ay), agent_radius,
                              self.COLORS["survivor_green"], self.COLORS["survivor_glow"])

        if agent_pos == phantom_pos:
            caught_text = self.font_title.render("CAUGHT!", True, self.COLORS["phantom_red"])
            caught_rect = caught_text.get_rect(center=(width // 2, height // 2))
            bg_rect = caught_rect.inflate(40, 20)
            pygame.draw.rect(surface, (0, 0, 0, 180), bg_rect, border_radius=10)
            surface.blit(caught_text, caught_rect)

        self._add_watermark(surface, "PYGAME ESCAPE")

        return self.surface_to_image(surface)

    def _draw_phantom(self, surface: pygame.Surface, cx: int, cy: int, size: int):
        for i in range(4, 0, -1):
            glow_surface = pygame.Surface((size * 4, size * 4), pygame.SRCALPHA)
            pygame.draw.circle(glow_surface, (*self.COLORS["phantom_glow"], 25),
                             (size * 2, size * 2), size + i * 3)
            surface.blit(glow_surface, (cx - size * 2, cy - size * 2))

        body_color = self.COLORS["phantom_red"]

        pygame.draw.circle(surface, body_color, (cx, cy - size // 4), size)

        body_rect = pygame.Rect(cx - size, cy - size // 4, size * 2, size)
        pygame.draw.rect(surface, body_color, body_rect)

        wave_y = cy + size * 3 // 4
        wave_width = size * 2 // 3
        for i in range(3):
            wave_x = cx - size + i * wave_width + wave_width // 2
            points = [
                (wave_x - wave_width // 2, wave_y - size // 4),
                (wave_x, wave_y + size // 4),
                (wave_x + wave_width // 2, wave_y - size // 4)
            ]
            pygame.draw.polygon(surface, body_color, points)

        eye_y = cy - size // 4
        eye_size = size // 4
        pygame.draw.circle(surface, self.COLORS["white"], (cx - size // 3, eye_y), eye_size)
        pygame.draw.circle(surface, self.COLORS["white"], (cx + size // 3, eye_y), eye_size)

        pupil_size = eye_size // 2
        pygame.draw.circle(surface, self.COLORS["black"], (cx - size // 3 + 2, eye_y), pupil_size)
        pygame.draw.circle(surface, self.COLORS["black"], (cx + size // 3 + 2, eye_y), pupil_size)



    def draw_racetrack(
        self,
        agent_pos: Tuple[float, float],
        velocity: Tuple[int, int] = (0, 0),
        track_map: Optional[List[List[int]]] = None,
        trajectory: List[Tuple[float, float]] = None,
        cell_size: int = 15,
    ) -> np.ndarray:
        trajectory = trajectory or []

        if track_map:
            rows = len(track_map)
            cols = len(track_map[0]) if rows > 0 else 0
            padding = 15
            cell_size = max(cell_size, 12)
            width = cols * cell_size + 2 * padding
            height = rows * cell_size + 2 * padding + 25
        else:
            width, height = 600, 480
            padding = 15

        surface = pygame.Surface((width, height))
        surface.fill(self.COLORS["asphalt"])

        for i in range(0, width, 30):
            pygame.draw.line(surface, self.COLORS["asphalt_light"], (i, 0), (i, height), 1)
        for j in range(0, height, 30):
            pygame.draw.line(surface, self.COLORS["asphalt_light"], (0, j), (width, j), 1)

        if track_map:
            for row in range(rows):
                for col in range(cols):
                    x = padding + col * cell_size
                    y = padding + row * cell_size
                    rect = pygame.Rect(x, y, cell_size, cell_size)

                    cell_type = track_map[row][col]

                    if cell_type == 0:
                        pygame.draw.rect(surface, self.COLORS["black"], rect)
                    elif cell_type == 2:
                        pygame.draw.rect(surface, self.COLORS["start_green"], rect)
                    elif cell_type == 3:
                        pygame.draw.rect(surface, self.COLORS["finish_red"], rect)
                    else:
                        pygame.draw.rect(surface, self.COLORS["track_surface"], rect)
        else:
            self._draw_enhanced_track(surface, width, height)

        if len(trajectory) > 1:
            for i in range(1, len(trajectory)):
                prev = trajectory[i - 1]
                curr = trajectory[i]

                if track_map:
                    px = int(padding + prev[1] * cell_size + cell_size // 2)
                    py = int(padding + prev[0] * cell_size + cell_size // 2)
                    cx = int(padding + curr[1] * cell_size + cell_size // 2)
                    cy = int(padding + curr[0] * cell_size + cell_size // 2)
                else:
                    px = int(prev[1] * 30 + 100)
                    py = int(prev[0] * 30 + 200)
                    cx = int(curr[1] * 30 + 100)
                    cy = int(curr[0] * 30 + 200)

                alpha = int(100 + 155 * (i / len(trajectory)))
                color = (min(255, 50 + alpha), min(255, 150 + alpha // 2), 255)
                pygame.draw.line(surface, color, (px, py), (cx, cy), 3)

        if track_map:
            ax = int(padding + agent_pos[1] * cell_size + cell_size // 2)
            ay = int(padding + agent_pos[0] * cell_size + cell_size // 2)
        else:
            ax = int(agent_pos[1] * 30 + 100)
            ay = int(agent_pos[0] * 30 + 200)

        car_size = max(12, cell_size) if track_map else 16
        self._draw_race_car(surface, ax, ay, car_size, velocity)

        if velocity[0] != 0 or velocity[1] != 0:
            scale = cell_size * 2 if track_map else 30
            end_x = ax + velocity[1] * scale
            end_y = ay + velocity[0] * scale
            pygame.draw.line(surface, self.COLORS["velocity_arrow"], (ax, ay), (end_x, end_y), 4)
            self._draw_arrowhead(surface, ax, ay, end_x, end_y, self.COLORS["velocity_arrow"])

        self._add_watermark(surface, "PYGAME RACING")

        return self.surface_to_image(surface)

    def _draw_enhanced_track(self, surface: pygame.Surface, width: int, height: int):
        outer = [(60, 60), (width - 100, 60), (width - 100, height // 2),
                 (width // 2, height // 2), (width // 2, height - 80), (60, height - 80)]
        inner = [(120, 120), (width - 160, 120), (width - 160, height // 2 - 40),
                 (width // 2 + 60, height // 2 - 40), (width // 2 + 60, height - 140), (120, height - 140)]

        pygame.draw.polygon(surface, self.COLORS["track_surface"], outer)
        pygame.draw.polygon(surface, self.COLORS["asphalt"], inner)

        pygame.draw.lines(surface, self.COLORS["white"], True, outer, 4)
        pygame.draw.lines(surface, self.COLORS["white"], True, inner, 4)

        pygame.draw.line(surface, self.COLORS["start_green"], (60, 200), (120, 200), 8)
        start_text = self.font_medium.render("START", True, self.COLORS["start_green"])
        surface.blit(start_text, (65, 175))

        pygame.draw.line(surface, self.COLORS["finish_red"], (width - 160, 120), (width - 160, height // 2 - 40), 8)
        finish_text = self.font_medium.render("FINISH", True, self.COLORS["finish_red"])
        surface.blit(finish_text, (width - 155, height // 4))

    def _draw_race_car(self, surface: pygame.Surface, x: int, y: int,
                       size: int, velocity: Tuple[int, int]):
        if velocity[0] != 0 or velocity[1] != 0:
            angle = math.atan2(-velocity[0], velocity[1])
        else:
            angle = -math.pi / 2

        points = [
            (x + size * math.cos(angle), y + size * math.sin(angle)),
            (x + size * 0.7 * math.cos(angle + 2.4), y + size * 0.7 * math.sin(angle + 2.4)),
            (x + size * 0.3 * math.cos(angle + math.pi), y + size * 0.3 * math.sin(angle + math.pi)),
            (x + size * 0.7 * math.cos(angle - 2.4), y + size * 0.7 * math.sin(angle - 2.4)),
        ]

        shadow_points = [(p[0] + 2, p[1] + 2) for p in points]
        pygame.draw.polygon(surface, (20, 20, 30), shadow_points)

        pygame.draw.polygon(surface, self.COLORS["agent_red_light"], points)
        pygame.draw.polygon(surface, self.COLORS["white"], points, 2)

        cockpit_x = x + size * 0.2 * math.cos(angle)
        cockpit_y = y + size * 0.2 * math.sin(angle)
        pygame.draw.circle(surface, self.COLORS["agent_red"], (int(cockpit_x), int(cockpit_y)), size // 4)


    def draw_catcher(
        self,
        paddle_x: float,
        fruit_x: float,
        fruit_y: float,
        width: int = 450,
        height: int = 550,
        paddle_width: int = 80,
        score: int = 0,
        lives: int = 3,
    ) -> np.ndarray:
        surface = pygame.Surface((width, height))
        surface.fill(self.COLORS["arcade_bg"])

        for _ in range(50):
            sx = np.random.randint(0, width)
            sy = np.random.randint(40, height - 60)
            brightness = np.random.randint(30, 80)
            pygame.draw.circle(surface, (brightness, brightness, brightness + 20), (sx, sy), 1)

        for i in range(3, 0, -1):
            border_rect = pygame.Rect(5 - i, 5 - i, width - 10 + 2*i, height - 10 + 2*i)
            pygame.draw.rect(surface, (*self.COLORS["arcade_border"], 60 // i), border_rect, 2)
        pygame.draw.rect(surface, self.COLORS["arcade_border"], pygame.Rect(5, 5, width - 10, height - 10), 3)

        score_text = self.font_large.render(f"SCORE: {score}", True, self.COLORS["neon_green"])
        surface.blit(score_text, (20, 15))

        lives_text = self.font_large.render(f"LIVES: {lives}", True, self.COLORS["neon_pink"])
        surface.blit(lives_text, (width - 150, 15))

        paddle_y = height - 70
        paddle_height = 18

        for i in range(5, 0, -1):
            glow_rect = pygame.Rect(
                paddle_x - paddle_width // 2 - i,
                paddle_y - i,
                paddle_width + 2*i,
                paddle_height + 2*i
            )
            glow_surface = pygame.Surface((glow_rect.width, glow_rect.height), pygame.SRCALPHA)
            pygame.draw.rect(glow_surface, (*self.COLORS["paddle_glow"], 20),
                           glow_surface.get_rect(), border_radius=10)
            surface.blit(glow_surface, glow_rect.topleft)

        paddle_rect = pygame.Rect(paddle_x - paddle_width // 2, paddle_y, paddle_width, paddle_height)
        self._draw_rounded_rect(surface, paddle_rect, self.COLORS["paddle"], radius=8,
                               border=2, border_color=self.COLORS["paddle_glow"])

        fruit_radius = 18

        for i in range(4, 0, -1):
            pygame.draw.circle(surface, (*self.COLORS["fruit"], 30),
                             (int(fruit_x), int(fruit_y)), fruit_radius + i * 3)

        pygame.draw.circle(surface, self.COLORS["fruit"], (int(fruit_x), int(fruit_y)), fruit_radius)
        pygame.draw.circle(surface, self.COLORS["fruit_shine"],
                          (int(fruit_x) - 6, int(fruit_y) - 6), 6)
        pygame.draw.circle(surface, self.COLORS["white"],
                          (int(fruit_x), int(fruit_y)), fruit_radius, 2)

        ground_y = height - 35
        pygame.draw.line(surface, self.COLORS["neon_green"], (15, ground_y), (width - 15, ground_y), 3)

        self._add_watermark(surface, "PYGAME ARCADE")

        return self.surface_to_image(surface)


    def draw_taxi(
        self,
        taxi_pos: Tuple[int, int],
        passenger_loc: int = -1,
        destination: int = 0,
        grid_size: Tuple[int, int] = (5, 5),
        cell_size: int = 90,
    ) -> np.ndarray:
        rows, cols = grid_size
        padding = 25
        width = cols * cell_size + 2 * padding
        height = rows * cell_size + 2 * padding + 25

        depots = {
            0: (0, 0, self.COLORS["depot_red"], "R"),
            1: (0, 4, self.COLORS["depot_green"], "G"),
            2: (4, 0, self.COLORS["depot_yellow"], "Y"),
            3: (4, 3, self.COLORS["depot_blue"], "B"),
        }

        surface = pygame.Surface((width, height))
        surface.fill(self.COLORS["light_gray"])

        for i in range(1, rows):
            y = padding + i * cell_size
            pygame.draw.line(surface, (200, 200, 200), (padding, y), (width - padding, y), 1)
        for j in range(1, cols):
            x = padding + j * cell_size
            pygame.draw.line(surface, (200, 200, 200), (x, padding), (x, height - padding - 25), 1)

        for row in range(rows):
            for col in range(cols):
                x = padding + col * cell_size
                y = padding + row * cell_size
                rect = pygame.Rect(x + 3, y + 3, cell_size - 6, cell_size - 6)

                is_depot = False
                for depot_idx, (dr, dc, color, label) in depots.items():
                    if row == dr and col == dc:
                        shadow_rect = pygame.Rect(x + 5, y + 5, cell_size - 6, cell_size - 6)
                        pygame.draw.rect(surface, (100, 100, 100, 100), shadow_rect, border_radius=10)

                        self._draw_rounded_rect(surface, rect, color, radius=12)

                        label_surface = self.font_large.render(label, True, self.COLORS["black"])
                        label_rect = label_surface.get_rect(center=(x + cell_size // 2, y + cell_size // 2))
                        surface.blit(label_surface, label_rect)

                        if depot_idx == destination:
                            pygame.draw.rect(surface, self.COLORS["goal_green_light"], rect, 5, border_radius=12)

                        is_depot = True
                        break

                if not is_depot:
                    pygame.draw.rect(surface, self.COLORS["grid_line"], rect, 2, border_radius=6)

        if 0 <= passenger_loc <= 3:
            p_row, p_col, _, _ = depots[passenger_loc]
            px = padding + p_col * cell_size + cell_size // 2
            py = padding + p_row * cell_size + cell_size // 2 + 20

            self._draw_glow_circle(surface, (px, py), 12,
                                  self.COLORS["passenger"], self.COLORS["passenger_glow"])

        tx = padding + taxi_pos[1] * cell_size + cell_size // 4
        ty = padding + taxi_pos[0] * cell_size + cell_size // 4
        taxi_w = cell_size // 2
        taxi_h = cell_size // 2
        taxi_rect = pygame.Rect(tx, ty, taxi_w, taxi_h)

        shadow_rect = pygame.Rect(tx + 3, ty + 3, taxi_w, taxi_h)
        pygame.draw.rect(surface, (60, 60, 60), shadow_rect, border_radius=8)

        pygame.draw.rect(surface, self.COLORS["taxi_yellow"], taxi_rect, border_radius=8)
        highlight_rect = pygame.Rect(tx + 4, ty + 4, taxi_w - 8, 10)
        pygame.draw.rect(surface, self.COLORS["taxi_orange"], highlight_rect, border_radius=4)
        pygame.draw.rect(surface, self.COLORS["black"], taxi_rect, 2, border_radius=8)

        taxi_text = self.font_small.render("TAXI", True, self.COLORS["black"])
        text_rect = taxi_text.get_rect(center=taxi_rect.center)
        surface.blit(taxi_text, text_rect)

        if passenger_loc == 4:
            pygame.draw.circle(surface, self.COLORS["passenger"],
                             (tx + taxi_w // 2, ty - 8), 8)
            pygame.draw.circle(surface, self.COLORS["white"],
                             (tx + taxi_w // 2, ty - 8), 8, 2)

        self._add_watermark(surface, "PYGAME TAXI")

        return self.surface_to_image(surface)


    def _draw_arrow(self, surface: pygame.Surface, cx: int, cy: int,
                   direction: int, length: int, color: Tuple[int, int, int]) -> None:
        arrows = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}
        dx, dy = arrows.get(direction, (0, 0))
        end_x = cx + dx * length
        end_y = cy + dy * length

        pygame.draw.line(surface, color, (cx, cy), (end_x, end_y), 3)

        arrow_size = length // 3
        if direction == 0:
            points = [(end_x, end_y), (end_x - arrow_size//2, end_y + arrow_size),
                     (end_x + arrow_size//2, end_y + arrow_size)]
        elif direction == 1:
            points = [(end_x, end_y), (end_x - arrow_size, end_y - arrow_size//2),
                     (end_x - arrow_size, end_y + arrow_size//2)]
        elif direction == 2:
            points = [(end_x, end_y), (end_x - arrow_size//2, end_y - arrow_size),
                     (end_x + arrow_size//2, end_y - arrow_size)]
        else:
            points = [(end_x, end_y), (end_x + arrow_size, end_y - arrow_size//2),
                     (end_x + arrow_size, end_y + arrow_size//2)]

        pygame.draw.polygon(surface, color, points)

    def _draw_arrowhead(self, surface: pygame.Surface, x1: int, y1: int,
                        x2: int, y2: int, color: Tuple[int, int, int]) -> None:
        angle = math.atan2(y2 - y1, x2 - x1)
        arrow_length = 12
        arrow_angle = math.pi / 6

        left_x = x2 - arrow_length * math.cos(angle - arrow_angle)
        left_y = y2 - arrow_length * math.sin(angle - arrow_angle)
        right_x = x2 - arrow_length * math.cos(angle + arrow_angle)
        right_y = y2 - arrow_length * math.sin(angle + arrow_angle)

        pygame.draw.polygon(surface, color, [(x2, y2), (left_x, left_y), (right_x, right_y)])

    def _draw_star(self, surface: pygame.Surface, cx: int, cy: int,
                   radius: int, color: Tuple[int, int, int],
                   shine_color: Tuple[int, int, int] = None) -> None:
        points = []
        for i in range(10):
            angle = math.pi / 2 + i * math.pi / 5
            r = radius if i % 2 == 0 else radius // 2
            x = cx + r * math.cos(angle)
            y = cy - r * math.sin(angle)
            points.append((x, y))

        if shine_color:
            for i in range(3, 0, -1):
                glow_points = [(cx + (p[0] - cx) * (1 + i * 0.1),
                               cy + (p[1] - cy) * (1 + i * 0.1)) for p in points]
                glow_surface = pygame.Surface((radius * 4, radius * 4), pygame.SRCALPHA)
                offset_points = [(p[0] - cx + radius * 2, p[1] - cy + radius * 2) for p in glow_points]
                pygame.draw.polygon(glow_surface, (*shine_color, 40), offset_points)
                surface.blit(glow_surface, (cx - radius * 2, cy - radius * 2))

        pygame.draw.polygon(surface, color, points)
        pygame.draw.polygon(surface, self.COLORS["dark_gray"], points, 2)



_renderer_instance = None

def get_renderer() -> PygameRenderer:
    global _renderer_instance
    if _renderer_instance is None:
        _renderer_instance = PygameRenderer()
    return _renderer_instance

def render_grid_env(**kwargs) -> np.ndarray:
    return get_renderer().draw_grid_world(**kwargs)

def render_racetrack(**kwargs) -> np.ndarray:
    return get_renderer().draw_racetrack(**kwargs)

def render_catcher(**kwargs) -> np.ndarray:
    return get_renderer().draw_catcher(**kwargs)

def render_taxi(**kwargs) -> np.ndarray:
    return get_renderer().draw_taxi(**kwargs)

def render_portal_grid(**kwargs) -> np.ndarray:
    return get_renderer().draw_portal_grid(**kwargs)

def render_escape(**kwargs) -> np.ndarray:
    return get_renderer().draw_escape(**kwargs)
