from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any, List, Optional
import numpy as np


class BaseEnvironment(ABC):

    def __init__(self, seed: Optional[int] = None):
        self.np_random = np.random.RandomState(seed)
        self._state = None
        self._done = False
        self._total_reward = 0.0
        self._steps = 0

    @abstractmethod
    def reset(self) -> Any:
        pass

    @abstractmethod
    def step(self, action: int) -> Tuple[Any, float, bool, Dict[str, Any]]:
        pass

    @abstractmethod
    def get_state(self) -> Any:
        pass

    @abstractmethod
    def get_render_data(self) -> Dict[str, Any]:
        pass

    @property
    @abstractmethod
    def action_space_size(self) -> int:
        pass

    @property
    @abstractmethod
    def state_space_size(self) -> int:
        pass

    def seed(self, seed: Optional[int] = None) -> None:
        self.np_random = np.random.RandomState(seed)

    @property
    def is_done(self) -> bool:
        return self._done

    @property
    def total_reward(self) -> float:
        return self._total_reward

    @property
    def steps_taken(self) -> int:
        return self._steps

    def get_valid_actions(self) -> List[int]:
        return list(range(self.action_space_size))

    def _clip_position(self, pos: Tuple[int, int],
                       grid_size: Tuple[int, int]) -> Tuple[int, int]:
        row = max(0, min(pos[0], grid_size[0] - 1))
        col = max(0, min(pos[1], grid_size[1] - 1))
        return (row, col)
