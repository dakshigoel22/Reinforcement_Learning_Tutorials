"""
Dyna-Q Implementation (25 points)

Tabular Dyna-Q (Sutton & Barto, 2018, Section 8.2). On every real time
step the agent:

  (a) observes S,
  (b) picks A with an epsilon-greedy policy on Q,
  (c) takes A and observes R, S',
  (d) Direct RL: one Q-learning update
          Q(S, A) <- Q(S, A) + alpha * [R + gamma * max_a Q(S', a) - Q(S, A)]
  (e) Model learning: Model(S, A) <- (R, S')   (the maze is deterministic)
  (f) Planning: repeat n times
          S, A <- a random previously observed state-action pair
          R, S' <- Model(S, A)
          the same Q-learning update on the simulated transition.

Steps (d) and (f) use real and simulated experience respectively with the
same update rule. The model only contains pairs the agent has actually
executed, so Dyna-Q has no reason to retry an action whose remembered
outcome looks worse than the current greedy path.
"""

import numpy as np

from maze import ACTIONS

GAMMA = 0.95          # discount factor
ALPHA = 1.0           # learning rate (fine for a deterministic maze)
EPSILON = 0.1         # exploration rate for epsilon-greedy
PLANNING_STEPS = 10   # n, simulated updates per real step


class DynaQAgent:
    """Tabular Dyna-Q agent for a grid maze with (row, col) states.

    Attributes:
        n_actions (int): number of actions (4).
        gamma (float): discount factor.
        alpha (float): step size of the Q-learning update.
        epsilon (float): probability of a random action.
        planning_steps (int): number of planning updates per real step.
        rng (np.random.Generator): source of all randomness in the agent.
        q (np.ndarray): action values, shape (n_rows, n_cols, n_actions).
        model (dict): (state, action) -> (reward, next_state, terminal).
    """

    def __init__(self, n_rows, n_cols, n_actions=len(ACTIONS), gamma=GAMMA,
                 alpha=ALPHA, epsilon=EPSILON, planning_steps=PLANNING_STEPS,
                 rng=None):
        """Create an agent with Q = 0 everywhere and an empty model.

        Args:
            n_rows (int): number of maze rows.
            n_cols (int): number of maze columns.
            n_actions (int): number of actions. Default 4.
            gamma (float): discount factor. Default 0.95.
            alpha (float): learning rate. Default 1.0.
            epsilon (float): exploration rate. Default 0.1.
            planning_steps (int): planning updates per real step. Default 10.
            rng (np.random.Generator, optional): random generator. A new
                unseeded one is created if not given.
        """
        self.n_actions = n_actions
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon
        self.planning_steps = planning_steps
        self.rng = rng if rng is not None else np.random.default_rng()

        self.q = np.zeros((n_rows, n_cols, n_actions))
        self.model = {}
        # Keys of `model` kept in a list so a random pair can be drawn in O(1).
        self._model_keys = []

    # Action selection
    def greedy_action(self, state):
        """Return an action with the highest Q(state, .), ties broken randomly.

        Random tie-breaking matters early on, when all values are 0;
        always picking the first action would make the agent walk into
        the top wall over and over.
        """
        values = self.q[state]
        best_actions = np.flatnonzero(values == values.max())
        return int(self.rng.choice(best_actions))

    def select_action(self, state):
        """Epsilon-greedy action selection on the current Q-table."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.greedy_action(state)

    # Learning
    def q_update(self, state, action, reward, next_state, terminal):
        """One-step Q-learning update, used for both real and simulated steps.

        Args:
            state (tuple[int, int]): S.
            action (int): A.
            reward (float): R (for Dyna-Q+ planning this includes the bonus).
            next_state (tuple[int, int]): S'.
            terminal (bool): True if S' is the goal, so there is no
                bootstrapped value after it.
        """
        target = reward
        if not terminal:
            target += self.gamma * self.q[next_state].max()
        self.q[state][action] += self.alpha * (target - self.q[state][action])

    def update_model(self, state, action, reward, next_state, terminal, time_step):
        """Model learning: remember the last observed outcome of (S, A).

        `time_step` is unused by Dyna-Q; Dyna-Q+ overrides this method and
        needs it to track tau.
        """
        key = (state, action)
        if key not in self.model:
            self._model_keys.append(key)
        self.model[key] = (reward, next_state, terminal)

    def planning_reward(self, state, action, reward, time_step):
        """Reward used for a simulated transition. Dyna-Q uses the model's R."""
        return reward

    def plan(self, time_step):
        """Planning: n Q-learning updates on transitions drawn from the model."""
        if not self._model_keys:
            return
        for _ in range(self.planning_steps):
            # Uniformly random previously observed state-action pair.
            state, action = self._model_keys[self.rng.integers(len(self._model_keys))]
            reward, next_state, terminal = self.model[(state, action)]
            reward = self.planning_reward(state, action, reward, time_step)
            self.q_update(state, action, reward, next_state, terminal)

    def learn(self, state, action, reward, next_state, terminal, time_step):
        """Run steps (d)-(f) of Dyna-Q for one real transition.

        Args:
            state (tuple[int, int]): S.
            action (int): A.
            reward (float): R observed from the environment.
            next_state (tuple[int, int]): S' observed from the environment.
            terminal (bool): True if S' is the goal.
            time_step (int): index of this real step (1-based).
        """
        # (d) Direct RL on the real transition.
        self.q_update(state, action, reward, next_state, terminal)
        # (e) Model learning.
        self.update_model(state, action, reward, next_state, terminal, time_step)
        # (f) Planning with simulated transitions.
        self.plan(time_step)
