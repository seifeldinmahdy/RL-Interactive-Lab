"""
RL Algorithms Package.
Contains implementations of various reinforcement learning algorithms.
"""

from .utils import (
    epsilon_greedy_policy,
    create_q_table,
    decay_epsilon,
    get_greedy_action,
    get_max_q_value,
)
from .q_learning import QLearningAgent
from .sarsa import SARSAAgent
from .policy_iteration import PolicyIterationAgent
from .value_iteration import ValueIterationAgent
from .td0 import TD0Agent
from .nstep_td import NStepTDAgent
from .mc_first_visit import MCFirstVisitAgent
from .mc_every_visit import MCEveryVisitAgent
from .mc_epsilon_greedy import MCEpsilonGreedyAgent
from .mc_exploring_starts import MCExploringStartsAgent

__all__ = [
    'epsilon_greedy_policy',
    'create_q_table',
    'decay_epsilon',
    'get_greedy_action',
    'get_max_q_value',
    'QLearningAgent',
    'SARSAAgent',
    'TD0Agent',
    'NStepTDAgent',
    'MCFirstVisitAgent',
    'MCEveryVisitAgent',
    'MCEpsilonGreedyAgent',
    'MCExploringStartsAgent',
    'PolicyIterationAgent',
    'ValueIterationAgent',
]


AGENTS = {
    "Q-Learning": QLearningAgent,
    "SARSA": SARSAAgent,
    "TD(0)": TD0Agent,
    "n-Step TD": NStepTDAgent,
    "Monte Carlo First-visit": MCFirstVisitAgent,
    "Monte Carlo Every-visit": MCEveryVisitAgent,
    "MC Epsilon-Greedy": MCEpsilonGreedyAgent,
    "MC Exploring Starts": MCExploringStartsAgent,
    "Policy Iteration": PolicyIterationAgent,
    "Value Iteration": ValueIterationAgent,
}


def get_agent(name, actions, **kwargs):
    """
    Factory function to create an agent by name.

    Args:
        name: Name of the algorithm
        actions: List of possible action indices
        **kwargs: Additional arguments (alpha, gamma, epsilon, theta, n)

    Returns:
        Instance of the requested agent

    Raises:
        ValueError: If algorithm name is not recognized
    """
    if name not in AGENTS:
        raise ValueError(f"Unknown algorithm: {name}. Available: {list(AGENTS.keys())}")
    return AGENTS[name](actions, **kwargs)
