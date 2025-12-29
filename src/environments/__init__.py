from .base_env import BaseEnvironment
from .grid_variants import PortalGrid, CliffWalking, EscapePhantom
from .complex_envs import Racetrack, Taxi, Catcher

__all__ = [
    'BaseEnvironment',
    'PortalGrid',
    'CliffWalking',
    'EscapePhantom',
    'Racetrack',
    'Taxi',
    'Catcher',
]

ENVIRONMENTS = {
    "Portal Grid": PortalGrid,
    "Escape the Phantom": EscapePhantom,
    "Cliff Walking": CliffWalking,
    "Racetrack": Racetrack,
    "Taxi": Taxi,
    "Catcher": Catcher,
}


def get_environment(name: str, **kwargs) -> BaseEnvironment:
    if name not in ENVIRONMENTS:
        raise ValueError(f"Unknown environment: {name}. Available: {list(ENVIRONMENTS.keys())}")
    return ENVIRONMENTS[name](**kwargs)
