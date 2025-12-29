import random
from collections import defaultdict


class MCEpsilonGreedyAgent:
    def __init__(self, actions, gamma=0.99, epsilon=0.1):
        self.actions = actions
        self.gamma = gamma
        self.epsilon = epsilon

        self.Q = defaultdict(lambda: defaultdict(float))

        self.N = defaultdict(lambda: defaultdict(int))

        self.episode_rewards = []
        self.episode_lengths = []

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)

        if state in self.Q and self.Q[state]:
            return max(self.Q[state], key=self.Q[state].get)

        return random.choice(self.actions)

    def train(self, env, episodes, callback=None, max_steps=1000):
        for episode in range(episodes):
            trajectory = []
            s = env.reset()
            done = False
            steps = 0

            while not done and steps < max_steps:
                a = self.choose_action(s)
                result = env.step(a)
                s_next, r, done = result[0], result[1], result[2]

                trajectory.append((s, a, r))
                s = s_next
                steps += 1

            G = 0.0
            visited = set()

            for t in range(len(trajectory) - 1, -1, -1):
                s, a, r = trajectory[t]
                G = r + self.gamma * G

                if (s, a) not in visited:
                    visited.add((s, a))

                    self.N[s][a] += 1
                    alpha = 1.0 / self.N[s][a]
                    self.Q[s][a] += alpha * (G - self.Q[s][a])

            episode_reward = sum(r for _, _, r in trajectory)
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(len(trajectory))

            if callback:
                info = {
                    "episode": episode,
                    "reward": episode_reward,
                    "steps": len(trajectory),
                    "render_data": env.get_render_data(),
                }
                callback(s, episode, episode_reward, info)

        return self.Q

    def update(self, s, a, r, s_next, done):
        pass

    def get_policy(self):
        policy = {}
        for state in self.Q:
            if self.Q[state]:
                policy[state] = max(self.Q[state], key=self.Q[state].get)
        return policy

    def get_value_function(self):
        V = {}
        for state in self.Q:
            if self.Q[state]:
                V[state] = max(self.Q[state].values())
        return V

    def set_epsilon(self, epsilon):
        self.epsilon = epsilon
