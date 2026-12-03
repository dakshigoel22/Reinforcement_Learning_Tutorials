"""
Implements the K-Armed Bandit environment.

Each of the K arms has a true action value q*(a) drawn from a standard
normal distribution N(0, 1). Pulling arm `a` returns a stochastic reward
drawn from N(q*(a), 1), i.e. centered on the true action value with unit
variance. This is the classic "10-armed testbed" setup from Sutton &
Barto, "Reinforcement Learning: An Introduction".
"""

import numpy as np


class KArmedBandit:
    """A stationary K-armed bandit environment.

    Attributes:
        k (int): number of arms.
        q_star (np.ndarray): true action values for each arm, shape (k,).
    """

    def __init__(self, k=10, seed=None):
        """Initialize the bandit with k arms.

        Args:
            k (int): number of arms (actions). Default 10.
            seed (int, optional): seed for a private RandomState so
                individual bandit instances can be reproduced independently
                of global numpy random state.
        """
        self.k = k
        self._rng = np.random.RandomState(seed)
        # True action values q*(a) ~ N(0, 1) for a = 1, ..., k
        self.q_star = self._rng.normal(loc=0.0, scale=1.0, size=self.k)

    def step(self, action):
        """Pull the given arm and return a stochastic reward.

        Reward ~ N(q_star[action], 1).

        Args:
            action (int): index of the arm to pull, 0 <= action < k.

        Returns:
            float: sampled reward.
        """
        if not (0 <= action < self.k):
            raise ValueError(f"action must be in [0, {self.k}), got {action}")
        return self._rng.normal(loc=self.q_star[action], scale=1.0)

    def optimal_action(self):
        """Return the index of the arm with the highest true action value.

        Returns:
            int: index of the optimal arm.
        """
        return int(np.argmax(self.q_star))