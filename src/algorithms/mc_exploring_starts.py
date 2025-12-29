import random
from collections import defaultdict


class MCExploringStartsAgent:

    def __init__(self, actions, gamma=0.99, epsilon=0.0):

        self.actions = actions
        self.gamma = gamma
        self.epsilon = epsilon

        self.Q = defaultdict(lambda: defaultdict(float))

        self.returns = defaultdict(list)

        self.known_states = set()

        self.episode_rewards = []
        self.episode_lengths = []

    def choose_action(self, state):
        if state in self.Q and self.Q[state]:
            return max(self.Q[state], key=self.Q[state].get)

        return random.choice(self.actions)

    def _discover_states(self, env, num_episodes=100):
        for _ in range(num_episodes):
            s = env.reset()
            self.known_states.add(s)
            done = False
            steps = 0

            while not done and steps < 100:
                a = random.choice(self.actions)
                result = env.step(a)
                s_next, _, done = result[0], result[1], result[2]
                self.known_states.add(s_next)
                s = s_next
                steps += 1

    def train(self, env, episodes, callback=None, max_steps=1000):
        if not self.known_states:
            self._discover_states(env, num_episodes=50)

        for episode in range(episodes):

            if self.known_states and hasattr(env, 'agent_pos'):
                start_state = random.choice(list(self.known_states))
                if isinstance(start_state, tuple) and len(start_state) >= 2:
                    env.reset()
                    env.agent_pos = start_state[:2]
                    s = env.get_state()
                else:
                    s = env.reset()
            else:
                s = env.reset()

            first_action = random.choice(self.actions)

            trajectory = []

            result = env.step(first_action)
            s_next, r, done = result[0], result[1], result[2]
            trajectory.append((s, first_action, r))
            self.known_states.add(s)
            self.known_states.add(s_next)
            s = s_next
            steps = 1

            while not done and steps < max_steps:
                a = self.choose_action(s)
                result = env.step(a)
                s_next, r, done = result[0], result[1], result[2]

                trajectory.append((s, a, r))
                self.known_states.add(s_next)
                s = s_next
                steps += 1

            G = 0.0
            visited = set()

            for t in range(len(trajectory) - 1, -1, -1):
                s, a, r = trajectory[t]
                G = r + self.gamma * G

                if (s, a) not in visited:
                    visited.add((s, a))
                    self.returns[(s, a)].append(G)

                    self.Q[s][a] = sum(self.returns[(s, a)]) / len(self.returns[(s, a)])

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
