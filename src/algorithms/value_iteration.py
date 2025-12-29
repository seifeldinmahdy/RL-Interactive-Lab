import random
from collections import defaultdict


class ValueIterationAgent:

    def __init__(self, actions, gamma=0.9, theta=0.0001):
        self.actions = actions
        self.gamma = gamma
        self.theta = theta

        self.V = defaultdict(float)

        self.policy = {}

        self.iterations = 0

    def _get_all_states(self, env):
        states = set()

        if hasattr(env, 'grid_size'):
            rows, cols = env.grid_size
            for r in range(rows):
                for c in range(cols):
                    states.add((r, c))
        else:
            for _ in range(1000):
                state = env.reset()
                states.add(state)
                done = False
                steps = 0
                while not done and steps < 100:
                    action = random.choice(self.actions)
                    result = env.step(action)
                    next_state = result[0]
                    done = result[2]
                    states.add(next_state)
                    steps += 1

        return states

    def _step_model(self, env, state, action):
        if hasattr(env, 'grid_size') and hasattr(env, 'goal_pos'):
            rows, cols = env.grid_size
            row, col = state

            moves = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
            dr, dc = moves.get(action, (0, 0))

            new_row = max(0, min(row + dr, rows - 1))
            new_col = max(0, min(col + dc, cols - 1))
            next_state = (new_row, new_col)

            goal = env.goal_pos
            if next_state == goal:
                reward = 10.0
                done = True
            else:
                reward = -1.0
                done = False

            return next_state, reward, done

        env.agent_pos = state
        result = env.step(action)
        return result[0], result[1], result[2]

    def value_iteration(self, env, states):
        goal = getattr(env, 'goal_pos', None)

        while True:
            delta = 0

            for s in states:
                if goal and s == goal:
                    continue

                old_v = self.V[s]

                action_values = []
                for a in self.actions:
                    next_state, reward, done = self._step_model(env, s, a)

                    if done:
                        q_value = reward
                    else:
                        q_value = reward + self.gamma * self.V[next_state]

                    action_values.append(q_value)

                self.V[s] = max(action_values)

                delta = max(delta, abs(old_v - self.V[s]))

            self.iterations += 1

            if delta < self.theta:
                break

    def extract_policy(self, env, states):
        goal = getattr(env, 'goal_pos', None)

        for s in states:
            if goal and s == goal:
                self.policy[s] = 0
                continue

            action_values = {}
            for a in self.actions:
                next_state, reward, done = self._step_model(env, s, a)

                if done:
                    action_values[a] = reward
                else:
                    action_values[a] = reward + self.gamma * self.V[next_state]

            self.policy[s] = max(action_values, key=action_values.get)

    def train(self, env, max_iterations=1000, callback=None):
        states = self._get_all_states(env)


        goal = getattr(env, 'goal_pos', None)

        for iteration in range(max_iterations):
            delta = 0

            for s in states:
                if goal and s == goal:
                    continue

                old_v = self.V[s]

                action_values = []
                for a in self.actions:
                    next_state, reward, done = self._step_model(env, s, a)

                    if done:
                        q_value = reward
                    else:
                        q_value = reward + self.gamma * self.V[next_state]

                    action_values.append(q_value)

                self.V[s] = max(action_values)
                delta = max(delta, abs(old_v - self.V[s]))

            self.iterations = iteration + 1

            self.extract_policy(env, states)

            if callback:
                callback(iteration, self.V.copy(), self.policy.copy())

            if delta < self.theta:
                break

        self.extract_policy(env, states)

        return self.policy, self.V

    def get_policy(self):
        return dict(self.policy)

    def get_value_function(self):
        return dict(self.V)

    def choose_action(self, state):
        return self.policy.get(state, random.choice(self.actions))
