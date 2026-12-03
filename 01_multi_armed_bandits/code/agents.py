"""
Part 2: Greedy Action-Value Method (20 points)
Implement a Greedy Bandit Agent.
Requirements:
1. Initialize all action-value estimates to zero.
2. Select the action with the highest estimated value.
3. Update estimates using the sample-average method:
    Q_{n+1}(a) = Q_n(a) + (1 / N(a)) * (R_n - Q_n(a))

where:
- Q_n(a) : current estimate
- N(a) : number of times action (a) has been selected
Evaluate performance over:
- 1,000 time steps
- 200 independent runs.
"""

import numpy as np


class GreedyAgent:
    """A purely greedy action-value agent (equivalent to epsilon = 0)."""

    def __init__(self, k=10, seed=None):
        """Initialize action-value estimates and action counts to zero.

        Args:
            k (int): number of actions.
            seed (int, optional): seed for the agent's private RNG, used
                only to break ties randomly among equally-valued actions.
        """
        self.k = k
        self.q_estimates = np.zeros(k)
        self.action_counts = np.zeros(k, dtype=int)
        self._rng = np.random.RandomState(seed)

    def select_action(self):
        """Select the action with the highest estimated value.

        Ties are broken uniformly at random (rather than always picking
        the lowest index) so early ties at zero don't bias the run.
        """
        max_value = np.max(self.q_estimates)
        best_actions = np.flatnonzero(self.q_estimates == max_value)
        return self._rng.choice(best_actions)

    def update(self, action, reward):
        """Update the sample-average estimate for the given action.
        Args:
            action (int): the action that was taken.
            reward (float): the reward that was received.
        """
        self.action_counts[action] += 1
        n = self.action_counts[action]
        self.q_estimates[action] += (reward - self.q_estimates[action]) / n


'''
Part 3: ε-Greedy Agent (25 points)
Implement an ε-Greedy Agent.
Evaluate the following values:
-  ε = 0.0
-  ε = 0.01
-  ε = 0.10
At each decision step:
- With probability ε, select a random action.
- Otherwise, select the greedy action.
Run experiments for:
- 1,000 steps
- 200 independent runs

'''
class EpsilonGreedyAgent:
    """An epsilon-greedy action-value agent.
    With probability epsilon, selects a uniformly random action
    (exploration). Otherwise, selects the greedy action (exploitation).
    epsilon = 0.0 reduces this exactly to the GreedyAgent above.
    """

    def __init__(self, k=10, epsilon=0.1, seed=None):
        """Initialize action-value estimates, counts, and epsilon.

        Args:
            k (int): number of actions.
            epsilon (float): probability of taking a random (exploratory)
                action at each step. Must be in [0, 1].
            seed (int, optional): seed for the agent's private RNG.
        """
        if not (0.0 <= epsilon <= 1.0):
            raise ValueError("epsilon must be in [0, 1]")
        self.k = k
        self.epsilon = epsilon
        self.q_estimates = np.zeros(k)
        self.action_counts = np.zeros(k, dtype=int)
        self._rng = np.random.RandomState(seed)

    def select_action(self):
        """Select an action using the epsilon-greedy rule."""
        if self._rng.random() < self.epsilon:
            return self._rng.randint(self.k)
        max_value = np.max(self.q_estimates)
        best_actions = np.flatnonzero(self.q_estimates == max_value)
        return self._rng.choice(best_actions)

    def update(self, action, reward):
        """Update the sample-average estimate for the given action.

        Args:
            action (int): the action that was taken.
            reward (float): the reward that was received.
        """
        self.action_counts[action] += 1
        n = self.action_counts[action]
        self.q_estimates[action] += (reward - self.q_estimates[action]) / n