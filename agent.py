import numpy as np

class QMatrixAgent:
    def __init__(self, epsilon=1.0, lr=0.1, gamma=0.9):
        self.Q = {}                # Q-table
        self.epsilon = epsilon     # exploration rate
        self.lr = lr               # learning rate
        self.gamma = gamma         # discount factor

    def get_state_key(self, state):
        # convert numpy array to tuple
        return tuple(state)

    def get_Q_values(self, state):
        key = self.get_state_key(state)
        if key not in self.Q:
            self.Q[key] = np.zeros(9)   # initialize
        return self.Q[key]

    def choose_action(self, state, available_actions):
        if np.random.random() < self.epsilon:
            # explore: choose random legal action
            return np.random.choice(available_actions)

        # exploit: choose action with highest Q-value among legal moves
        q_values = self.get_Q_values(state)
        # pick best action from available ones
        best_action = max(available_actions, key=lambda a: q_values[a])
        return best_action

    def update(self, state, action, reward, next_state, done):
        state_key = self.get_state_key(state)
        next_key = self.get_state_key(next_state)

        q_values = self.get_Q_values(state_key)

        if done:
            target = reward
        else:
            next_q_values = self.get_Q_values(next_key)
            target = reward + self.gamma * np.max(next_q_values)

        # update Q
        q_values[action] += self.lr * (target - q_values[action])