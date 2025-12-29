import random
from collections import defaultdict


def epsilon_greedy_policy(Q, state, actions, epsilon):
    if random.random() < epsilon:
        return random.choice(actions)

    if state not in Q or len(Q[state]) == 0:
        return random.choice(actions)

    return max(Q[state], key=Q[state].get)


def create_q_table():
    return defaultdict(lambda: defaultdict(float))


def decay_epsilon(epsilon, epsilon_min, decay_rate):
    return max(epsilon_min, epsilon * decay_rate)


def get_greedy_action(Q, state, actions):
    if state not in Q or len(Q[state]) == 0:
        return random.choice(actions)
    return max(Q[state], key=Q[state].get)


def get_max_q_value(Q, state, actions):
    if state not in Q or len(Q[state]) == 0:
        return 0.0
    return max(Q[state].values())
