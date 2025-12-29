import random
from collections import defaultdict

class TD0Agent:

    def __init__(self, actions, alpha=0.1, gamma=0.9, epsilon=0.1):
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

        self.V = defaultdict(float)

        self.Q = self.V

        self.episode_rewards = []
        self.episode_lengths = []

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)

        return random.choice(self.actions)

    def update(self, s, a, r, s_next, done):
        current_v = self.V[s]

        if done:
            td_target = r
        else:
            td_target = r + self.gamma * self.V[s_next]

        td_error = td_target - current_v

        self.V[s] = current_v + self.alpha * td_error

    def train(self, env, episodes, callback=None, max_steps=1000):
        for episode in range(episodes):
            s = env.reset()
            done = False
            episode_reward = 0
            steps = 0

            while not done and steps < max_steps:
                a = self.choose_action(s)

                result = env.step(a)
                s_next, r, done = result[0], result[1], result[2]

                self.update(s, a, r, s_next, done)

                if callback:
                    info = {
                        "episode": episode,
                        "step": steps,
                        "action": a,
                        "reward": r,
                        "done": done,
                        "value": self.V[s],
                        "render_data": env.get_render_data(),
                    }
                    callback(s, episode, r, info)

                s = s_next
                episode_reward += r
                steps += 1

            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(steps)

        return self.V

    def get_policy(self):
        return {}

    def get_value_function(self):
        return dict(self.V)

    def set_epsilon(self, epsilon):
        self.epsilon = epsilon
