import random
from collections import defaultdict, deque


class NStepTDAgent:

    def __init__(self, actions, n=3, alpha=0.1, gamma=0.9, epsilon=0.1):
        self.actions = actions
        self.n = n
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

    def compute_n_step_return(self, rewards, states, t, T):
        n = self.n

        tau = min(t + n, T)

        G = 0.0
        for i in range(t, tau):
            G += (self.gamma ** (i - t)) * rewards[i]

        if tau < T:
            G += (self.gamma ** n) * self.V[states[tau]]

        return G

    def train(self, env, episodes, callback=None, max_steps=1000):
        for episode in range(episodes):
            s = env.reset()
            done = False

            states = [s]
            actions = []
            rewards = []

            t = 0
            T = float('inf')

            while True:
                if t < T:
                    a = self.choose_action(states[t])
                    result = env.step(a)
                    s_next, r, done = result[0], result[1], result[2]

                    actions.append(a)
                    rewards.append(r)
                    states.append(s_next)

                    if callback:
                        info = {
                            "episode": episode,
                            "step": t,
                            "action": a,
                            "reward": r,
                            "done": done,
                            "value": self.V[states[t]],
                            "render_data": env.get_render_data(),
                        }
                        callback(states[t], episode, r, info)

                    if done or t >= max_steps - 1:
                        T = t + 1

                tau = t - self.n + 1

                if tau >= 0:
                    G = self.compute_n_step_return(rewards, states, tau, T)

                    s_tau = states[tau]
                    td_error = G - self.V[s_tau]
                    self.V[s_tau] = self.V[s_tau] + self.alpha * td_error

                t += 1

                if tau >= T - 1:
                    break

            episode_reward = sum(rewards)
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(len(rewards))

        return self.V

    def update(self, s, a, r, s_next, done):
        current_v = self.V[s]

        if done:
            td_target = r
        else:
            td_target = r + self.gamma * self.V[s_next]

        td_error = td_target - current_v
        self.V[s] = current_v + self.alpha * td_error

    def get_policy(self):
        return {}

    def get_value_function(self):
        return dict(self.V)

    def set_epsilon(self, epsilon):
        self.epsilon = epsilon
