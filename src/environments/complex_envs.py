
from typing import Tuple, Dict, Any, List, Optional
import numpy as np
from .base_env import BaseEnvironment



class Racetrack(BaseEnvironment):

    ACCELERATIONS = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),  (0, 0),  (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]

    MAX_VELOCITY = 3

    def __init__(self, seed: Optional[int] = None):
        super().__init__(seed)

        self.track = self._create_l_track()
        self.grid_size = (len(self.track), len(self.track[0]))

        self.start_positions = []
        self.finish_positions = []
        for r in range(self.grid_size[0]):
            for c in range(self.grid_size[1]):
                if self.track[r][c] == 2:
                    self.start_positions.append((r, c))
                elif self.track[r][c] == 3:
                    self.finish_positions.append((r, c))

        self.x, self.y = 0, 0
        self.vx, self.vy = 0, 0
        self._done = False
        self.trajectory: List[Tuple[int, int]] = []

    def _create_l_track(self) -> List[List[int]]:
        track = [[0 for _ in range(15)] for _ in range(15)]

        for r in range(11):
            for c in range(3, 7):
                track[r][c] = 1

        for r in range(8, 11):
            for c in range(3, 14):
                track[r][c] = 1

        for r in range(2, 5):
            track[r][3] = 2

        for r in range(8, 11):
            track[r][13] = 3

        return track

    def reset(self) -> Tuple[int, int, int, int]:
        start = self.start_positions[self.np_random.randint(len(self.start_positions))]
        self.x, self.y = start
        self.vx, self.vy = 0, 0
        self._done = False
        self._total_reward = 0.0
        self._steps = 0
        self.trajectory = [(self.x, self.y)]
        return self._get_state()

    def _get_state(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.vx, self.vy)

    def step(self, action: int) -> Tuple[Tuple[int, int, int, int], float, bool, Dict[str, Any]]:
        if self._done:
            return self._get_state(), 0.0, True, {"message": "Episode already done"}

        dvx, dvy = self.ACCELERATIONS[action]

        self.vx = max(-self.MAX_VELOCITY, min(self.vx + dvx, self.MAX_VELOCITY))
        self.vy = max(-self.MAX_VELOCITY, min(self.vy + dvy, self.MAX_VELOCITY))

        new_x = self.x + self.vx
        new_y = self.y + self.vy

        crossed_finish = False
        hit_wall = False

        path = self._get_path(self.x, self.y, new_x, new_y)

        for px, py in path[1:]:
            if not (0 <= px < self.grid_size[0] and 0 <= py < self.grid_size[1]):
                hit_wall = True
                break
            cell = self.track[px][py]
            if cell == 0:
                hit_wall = True
                break
            elif cell == 3:
                crossed_finish = True
                self.x, self.y = px, py
                break
        else:
            self.x, self.y = new_x, new_y

        self.trajectory.append((self.x, self.y))
        if len(self.trajectory) > 50:
            self.trajectory = self.trajectory[-50:]

        info = {}
        if crossed_finish:
            reward = 0.0
            self._done = True
            info["message"] = "Finished!"
        elif hit_wall:
            reward = -5.0
            start = self.start_positions[self.np_random.randint(len(self.start_positions))]
            self.x, self.y = start
            self.vx, self.vy = 0, 0
            info["hit_wall"] = True
        else:
            reward = -1.0

        self._total_reward += reward
        self._steps += 1

        return self._get_state(), reward, self._done, info

    def _get_path(self, x1: int, y1: int, x2: int, y2: int) -> List[Tuple[int, int]]:
        path = [(x1, y1)]
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        steps = max(dx, dy, 1)

        for i in range(1, steps + 1):
            t = i / steps
            x = int(x1 + t * (x2 - x1))
            y = int(y1 + t * (y2 - y1))
            if (x, y) != path[-1]:
                path.append((x, y))

        return path

    def get_state(self) -> Tuple[int, int, int, int]:
        return self._get_state()

    def get_render_data(self) -> Dict[str, Any]:
        return {
            "agent_pos": (self.x, self.y),
            "velocity": (self.vx, self.vy),
            "track_map": self.track,
            "trajectory": self.trajectory.copy(),
        }

    @property
    def action_space_size(self) -> int:
        return 9

    @property
    def state_space_size(self) -> int:
        pos_size = self.grid_size[0] * self.grid_size[1]
        vel_size = (2 * self.MAX_VELOCITY + 1) ** 2
        return pos_size * vel_size



class Taxi(BaseEnvironment):

    DEPOTS = {
        0: (0, 0),
        1: (0, 4),
        2: (4, 0),
        3: (4, 3),
    }

    MOVES = {
        0: (1, 0),
        1: (-1, 0),
        2: (0, 1),
        3: (0, -1),
    }

    def __init__(self, seed: Optional[int] = None):
        super().__init__(seed)
        self.grid_size = (5, 5)

        self.walls = [
            ((0, 0), (0, 1)), ((1, 0), (1, 1)),
            ((0, 1), (0, 2)), ((1, 1), (1, 2)),
            ((3, 2), (3, 3)), ((4, 2), (4, 3)),
        ]

        self.taxi_row = 0
        self.taxi_col = 0
        self.passenger_loc = 0
        self.dest_idx = 0
        self._done = False

    def reset(self) -> Tuple[int, int, int, int]:
        self.taxi_row = self.np_random.randint(5)
        self.taxi_col = self.np_random.randint(5)
        self.passenger_loc = self.np_random.randint(4)

        self.dest_idx = self.np_random.randint(4)
        while self.dest_idx == self.passenger_loc:
            self.dest_idx = self.np_random.randint(4)

        self._done = False
        self._total_reward = 0.0
        self._steps = 0
        return self._get_state()

    def _get_state(self) -> Tuple[int, int, int, int]:
        return (self.taxi_row, self.taxi_col, self.passenger_loc, self.dest_idx)

    def step(self, action: int) -> Tuple[Tuple[int, int, int, int], float, bool, Dict[str, Any]]:
        if self._done:
            return self._get_state(), 0.0, True, {"message": "Episode already done"}

        info = {}
        reward = -1.0

        if action < 4:
            dr, dc = self.MOVES[action]
            new_row = self.taxi_row + dr
            new_col = self.taxi_col + dc

            if 0 <= new_row < 5 and 0 <= new_col < 5:
                self.taxi_row = new_row
                self.taxi_col = new_col

        elif action == 4:
            taxi_pos = (self.taxi_row, self.taxi_col)

            if self.passenger_loc < 4 and self.DEPOTS[self.passenger_loc] == taxi_pos:
                self.passenger_loc = 4
                info["pickup"] = True
            else:
                reward = -10.0
                info["illegal_pickup"] = True

        elif action == 5:
            taxi_pos = (self.taxi_row, self.taxi_col)

            if self.passenger_loc == 4:
                if self.DEPOTS[self.dest_idx] == taxi_pos:
                    reward = 20.0
                    self._done = True
                    info["message"] = "Successful delivery!"
                else:
                    reward = -10.0
                    info["wrong_dropoff"] = True
            else:
                reward = -10.0
                info["illegal_dropoff"] = True

        self._total_reward += reward
        self._steps += 1

        return self._get_state(), reward, self._done, info

    def get_state(self) -> Tuple[int, int, int, int]:
        return self._get_state()

    def get_render_data(self) -> Dict[str, Any]:
        return {
            "agent_pos": (self.taxi_row, self.taxi_col),
            "taxi_pos": (self.taxi_row, self.taxi_col),
            "passenger_loc": self.passenger_loc,
            "destination": self.dest_idx,
            "grid_size": self.grid_size,
        }

    @property
    def action_space_size(self) -> int:
        return 6

    @property
    def state_space_size(self) -> int:
        return 5 * 5 * 5 * 4

    def state_to_index(self, state: Tuple[int, int, int, int]) -> int:
        tr, tc, pl, di = state
        return ((tr * 5 + tc) * 5 + pl) * 4 + di



class Catcher(BaseEnvironment):

    ACTIONS = {
        0: 0,
        1: -1,
        2: 1,
    }

    def __init__(self, seed: Optional[int] = None, grid_width: int = 10, grid_height: int = 10):
        super().__init__(seed)
        self.grid_width = grid_width
        self.grid_height = grid_height

        self.paddle_x = grid_width // 2
        self.fruit_x = 0
        self.fruit_y = 0
        self.score = 0
        self.lives = 3
        self._done = False

    def reset(self) -> Tuple[int, int, int]:
        self.paddle_x = self.grid_width // 2
        self.fruit_x = self.np_random.randint(self.grid_width)
        self.fruit_y = 0
        self.score = 0
        self.lives = 3
        self._done = False
        self._total_reward = 0.0
        self._steps = 0
        return self._get_state()

    def _get_state(self) -> Tuple[int, int, int]:
        return (self.paddle_x, self.fruit_x, self.fruit_y)

    def step(self, action: int) -> Tuple[Tuple[int, int, int], float, bool, Dict[str, Any]]:
        if self._done:
            return self._get_state(), 0.0, True, {"message": "Game over"}

        info = {}
        reward = 0.0

        move = self.ACTIONS[action]
        self.paddle_x = max(0, min(self.paddle_x + move, self.grid_width - 1))

        self.fruit_y += 1

        if self.fruit_y >= self.grid_height - 1:
            if self.paddle_x == self.fruit_x:
                reward = 10.0
                self.score += 1
                info["caught"] = True
            else:
                reward = -10.0
                self.lives -= 1
                info["dropped"] = True

            self.fruit_x = self.np_random.randint(self.grid_width)
            self.fruit_y = 0

            if self.lives <= 0:
                self._done = True
                info["game_over"] = True

        self._total_reward += reward
        self._steps += 1

        return self._get_state(), reward, self._done, info

    def get_state(self) -> Tuple[int, int, int]:
        return self._get_state()

    def get_render_data(self) -> Dict[str, Any]:
        canvas_width = 400
        canvas_height = 500

        cell_width = canvas_width / self.grid_width
        cell_height = (canvas_height - 100) / self.grid_height

        paddle_pixel_x = self.paddle_x * cell_width + cell_width / 2
        fruit_pixel_x = self.fruit_x * cell_width + cell_width / 2
        fruit_pixel_y = 50 + self.fruit_y * cell_height

        return {
            "paddle_x": paddle_pixel_x,
            "fruit_x": fruit_pixel_x,
            "fruit_y": fruit_pixel_y,
            "score": self.score,
            "lives": self.lives,
            "grid_paddle_x": self.paddle_x,
            "grid_fruit_x": self.fruit_x,
            "grid_fruit_y": self.fruit_y,
        }

    @property
    def action_space_size(self) -> int:
        return 3

    @property
    def state_space_size(self) -> int:
        return self.grid_width * self.grid_width * self.grid_height

    def state_to_index(self, state: Tuple[int, int, int]) -> int:
        px, fx, fy = state
        return (px * self.grid_width + fx) * self.grid_height + fy
