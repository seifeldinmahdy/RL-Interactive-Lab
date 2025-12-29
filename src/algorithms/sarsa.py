import random
from collections import defaultdict
from .utils import epsilon_greedy_policy, create_q_table


class SARSAAgent:

    def __init__(self, actions, alpha=0.1, gamma=0.9, epsilon=0.1):
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

        self.Q = create_q_table()

        self.episode_rewards = []
        self.episode_lengths = []

    def choose_action(self, state):

        return epsilon_greedy_policy(self.Q, state, self.actions, self.epsilon)

    def update(self, s, a, r, s_next, a_next, done):
        current_q = self.Q[s][a]

        if done:
            next_q = 0.0
        else:
            next_q = self.Q[s_next][a_next]

        td_target = r + self.gamma * next_q

        td_error = td_target - current_q

        self.Q[s][a] = current_q + self.alpha * td_error

    def train(self, env, episodes, callback=None, max_steps=1000):
        for episode in range(episodes):
            s = env.reset()
            done = False
            episode_reward = 0
            steps = 0

            a = self.choose_action(s)

            while not done and steps < max_steps:
                result = env.step(a)
                s_next, r, done = result[0], result[1], result[2]

                a_next = self.choose_action(s_next)

                self.update(s, a, r, s_next, a_next, done)

                if callback:
                    info = {
                        "episode": episode,
                        "step": steps,
                        "action": a,
                        "reward": r,
                        "done": done,
                        "q_value": self.Q[s][a],
                        "render_data": env.get_render_data(),
                    }
                    callback(s, episode, r, info)

                s = s_next
                a = a_next
                episode_reward += r
                steps += 1

            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(steps)

        return self.Q

    def get_policy(self):
        policy = {}
        for state in self.Q:
            if self.Q[state]:
                policy[state] = max(self.Q[state], key=self.Q[state].get)
        return policy

    def get_value_function(self):
        values = {}
        for state in self.Q:
            if self.Q[state]:
                values[state] = max(self.Q[state].values())
        return values

    def set_epsilon(self, epsilon):
        self.epsilon = epsilon

    def decay_epsilon(self, decay_rate=0.995, min_epsilon=0.01):
        self.epsilon = max(min_epsilon, self.epsilon * decay_rate)
