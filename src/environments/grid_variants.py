
from typing import Tuple, Dict, Any, List, Optional
import numpy as np
from .base_env import BaseEnvironment



class PortalGrid(BaseEnvironment):

    PORTALS = {
        (1, 1): (3, 3),
    }

    ACTIONS = {
        0: (-1, 0),
        1: (0, 1),
        2: (1, 0),
        3: (0, -1),
    }

    def __init__(self, seed: Optional[int] = None):
        super().__init__(seed)
        self.grid_size = (5, 5)
        self.start_pos = (0, 0)
        self.goal_pos = (4, 4)
        self.walls: List[Tuple[int, int]] = []

        self.agent_pos = self.start_pos
        self._done = False

    def reset(self) -> Tuple[int, int]:
        self.agent_pos = self.start_pos
        self._done = False
        self._total_reward = 0.0
        self._steps = 0
        return self.agent_pos

    def step(self, action: int) -> Tuple[Tuple[int, int], float, bool, Dict[str, Any]]:
        if self._done:
            return self.agent_pos, 0.0, True, {"message": "Episode already done"}

        dr, dc = self.ACTIONS[action]
        new_row = self.agent_pos[0] + dr
        new_col = self.agent_pos[1] + dc
        new_pos = (new_row, new_col)

        if (0 <= new_row < self.grid_size[0] and
            0 <= new_col < self.grid_size[1] and
            new_pos not in self.walls):
            self.agent_pos = new_pos

        if self.agent_pos in self.PORTALS:
            self.agent_pos = self.PORTALS[self.agent_pos]

        reward = -1.0
        info = {"teleported": False}

        if self.agent_pos == self.goal_pos:
            reward = 10.0
            self._done = True
            info["message"] = "Goal reached!"

        self._total_reward += reward
        self._steps += 1

        return self.agent_pos, reward, self._done, info

    def get_state(self) -> Tuple[int, int]:
        return self.agent_pos

    def get_render_data(self) -> Dict[str, Any]:
        return {
            "agent_pos": self.agent_pos,
            "goal_pos": self.goal_pos,
            "grid_size": self.grid_size,
            "walls": self.walls,
            "portal_entrance": (1, 1),
            "portal_exit": (3, 3),
        }

    @property
    def action_space_size(self) -> int:
        return 4

    @property
    def state_space_size(self) -> int:
        return self.grid_size[0] * self.grid_size[1]

    def state_to_index(self, state: Tuple[int, int]) -> int:
        return state[0] * self.grid_size[1] + state[1]

    def index_to_state(self, index: int) -> Tuple[int, int]:
        return (index // self.grid_size[1], index % self.grid_size[1])



class CliffWalking(BaseEnvironment):

    ACTIONS = {
        0: (-1, 0),
        1: (0, 1),
        2: (1, 0),
        3: (0, -1),
    }

    def __init__(self, seed: Optional[int] = None):
        super().__init__(seed)
        self.grid_size = (4, 12)
        self.start_pos = (3, 0)
        self.goal_pos = (3, 11)

        self.cliff = [(3, c) for c in range(1, 11)]

        self.agent_pos = self.start_pos
        self._done = False

    def reset(self) -> Tuple[int, int]:
        self.agent_pos = self.start_pos
        self._done = False
        self._total_reward = 0.0
        self._steps = 0
        return self.agent_pos

    def step(self, action: int) -> Tuple[Tuple[int, int], float, bool, Dict[str, Any]]:
        if self._done:
            return self.agent_pos, 0.0, True, {"message": "Episode already done"}

        dr, dc = self.ACTIONS[action]
        new_row = self.agent_pos[0] + dr
        new_col = self.agent_pos[1] + dc

        new_row = max(0, min(new_row, self.grid_size[0] - 1))
        new_col = max(0, min(new_col, self.grid_size[1] - 1))
        new_pos = (new_row, new_col)

        self.agent_pos = new_pos

        if self.agent_pos in self.cliff:
            reward = -100.0
            self.agent_pos = self.start_pos
            info = {"fell_off_cliff": True}
        elif self.agent_pos == self.goal_pos:
            reward = -1.0
            self._done = True
            info = {"message": "Goal reached!"}
        else:
            reward = -1.0
            info = {}

        self._total_reward += reward
        self._steps += 1

        return self.agent_pos, reward, self._done, info

    def get_state(self) -> Tuple[int, int]:
        return self.agent_pos

    def get_render_data(self) -> Dict[str, Any]:
        return {
            "agent_pos": self.agent_pos,
            "goal_pos": self.goal_pos,
            "grid_size": self.grid_size,
            "walls": [],
            "holes": [],
            "style": "cliff",
        }

    @property
    def action_space_size(self) -> int:
        return 4

    @property
    def state_space_size(self) -> int:
        return self.grid_size[0] * self.grid_size[1]

    def state_to_index(self, state: Tuple[int, int]) -> int:
        return state[0] * self.grid_size[1] + state[1]



class EscapePhantom(BaseEnvironment):

    ACTIONS = {
        0: (-1, 0),
        1: (0, 1),
        2: (1, 0),
        3: (0, -1),
    }

    def __init__(self, seed: Optional[int] = None):
        super().__init__(seed)
        self.grid_size = (4, 4)
        self.start_pos = (0, 0)
        self.goal_pos = (3, 3)
        self.phantom_start = (0, 3)

        self.agent_pos = self.start_pos
        self.phantom_pos = self.phantom_start
        self._done = False

    def reset(self) -> Tuple[int, int, int, int]:
        self.agent_pos = self.start_pos
        self.phantom_pos = self.phantom_start
        self._done = False
        self._total_reward = 0.0
        self._steps = 0
        return self._get_full_state()

    def _get_full_state(self) -> Tuple[int, int, int, int]:
        return (self.agent_pos[0], self.agent_pos[1],
                self.phantom_pos[0], self.phantom_pos[1])

    def step(self, action: int) -> Tuple[Tuple[int, int, int, int], float, bool, Dict[str, Any]]:
        if self._done:
            return self._get_full_state(), 0.0, True, {"message": "Episode already done"}

        info = {}

        dr, dc = self.ACTIONS[action]
        new_row = max(0, min(self.agent_pos[0] + dr, self.grid_size[0] - 1))
        new_col = max(0, min(self.agent_pos[1] + dc, self.grid_size[1] - 1))
        self.agent_pos = (new_row, new_col)

        if self.agent_pos == self.goal_pos:
            reward = 20.0
            self._done = True
            info["message"] = "Escaped!"
            self._total_reward += reward
            self._steps += 1
            return self._get_full_state(), reward, self._done, info

        self._move_phantom()

        if self.agent_pos == self.phantom_pos:
            reward = -50.0
            self._done = True
            info["message"] = "Caught by phantom!"
        else:
            reward = -1.0

        self._total_reward += reward
        self._steps += 1

        return self._get_full_state(), reward, self._done, info

    def _move_phantom(self) -> None:
        if self.np_random.random() < 0.8:
            best_pos = self.phantom_pos
            best_dist = self._manhattan_distance(self.phantom_pos, self.agent_pos)

            for action in range(4):
                dr, dc = self.ACTIONS[action]
                new_row = max(0, min(self.phantom_pos[0] + dr, self.grid_size[0] - 1))
                new_col = max(0, min(self.phantom_pos[1] + dc, self.grid_size[1] - 1))
                new_pos = (new_row, new_col)

                dist = self._manhattan_distance(new_pos, self.agent_pos)
                if dist < best_dist:
                    best_dist = dist
                    best_pos = new_pos

            self.phantom_pos = best_pos
        else:
            action = self.np_random.randint(4)
            dr, dc = self.ACTIONS[action]
            new_row = max(0, min(self.phantom_pos[0] + dr, self.grid_size[0] - 1))
            new_col = max(0, min(self.phantom_pos[1] + dc, self.grid_size[1] - 1))
            self.phantom_pos = (new_row, new_col)

    def _manhattan_distance(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def get_state(self) -> Tuple[int, int, int, int]:
        return self._get_full_state()

    def get_render_data(self) -> Dict[str, Any]:
        return {
            "agent_pos": self.agent_pos,
            "phantom_pos": self.phantom_pos,
            "goal_pos": self.goal_pos,
            "grid_size": self.grid_size,
        }

    @property
    def action_space_size(self) -> int:
        return 4

    @property
    def state_space_size(self) -> int:
        return (self.grid_size[0] ** 2) * (self.grid_size[1] ** 2)

    def state_to_index(self, state: Tuple[int, int, int, int]) -> int:
        ar, ac, pr, pc = state
        return (ar * 4 * 4 * 4) + (ac * 4 * 4) + (pr * 4) + pc
