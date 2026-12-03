"""
Part 1 – Implement the Grid World Environment (20 points)
Create a Python module named gridworld.py that:
1. Represents the 4 × 4 grid.
2. Identifies terminal and non-terminal states.
3. Implements the transition dynamics.
4. Returns the next state and reward for any state-action pair.
Your implementation should clearly separate environment logic from solution
logic. 

Implementing the 4 x 4 Grid World environment (environment logic only). States are numbered row by row:

     0 |  1 |  2 |  3
     4 |  5 |  6 |  7
     8 |  9 | 10 | 11
    12 | 13 | 14 | 15

  - States 0 and 15 are terminal. Their value is fixed at 0 and the
    episode ends when either state is reached.
  - Four deterministic actions that are available: Up, Down, Left, Right.
  - An action that would take the agent off the grid leaves it where it
    is.
  - Every transition from a non-terminal state gives a reward of -1.

This file only describes the MDP (states, actions, dynamics, rewards).
"""

# Action indices. The order is fixed so that value tables, policies and
# arrow symbols all refer to the same action by the same index.
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTIONS = (UP, DOWN, LEFT, RIGHT)
ACTION_NAMES = ("Up", "Down", "Left", "Right")
ACTION_ARROWS = ("↑", "↓", "←", "→")  # ↑ ↓ ← →

# (row delta, column delta) for each action, indexed by action.
_ACTION_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class GridWorld:
    """A deterministic 4 x 4 Grid World MDP with -1 reward per step.

    Attributes:
        size (int): side length of the square grid (4 by default).
        n_states (int): total number of states (size * size) = 16 .
        n_actions (int): number of actions (4).
        terminal_states (frozenset[int]): indices of the terminal states.
        step_reward (float): reward for every non-terminal transition.
    """

    def __init__(self, size=4, terminal_states=None, step_reward=-1.0):
        """Build the grid.

        Args:
            size (int): side length of the grid. Default 4.
            terminal_states (iterable[int], optional): terminal state
                indices. Default is the upper-left (0) and lower-right
                (size*size - 1) corners.
            step_reward (float): reward for each transition. Default -1.
        """
        self.size = size
        self.n_states = size * size 
        self.n_actions = len(ACTIONS)
        if terminal_states is None: #if the terminal states are not provided, set them to the default values
            terminal_states = (0, self.n_states - 1)
        self.terminal_states = frozenset(terminal_states) #a set that can't be changed after it's created.
        self.step_reward = float(step_reward) #reward for each transition, converted to a float.

    
    # State space
    @property
    def states(self):
        """All state indices, 0 .. n_states - 1."""
        return range(self.n_states)

    @property
    def non_terminal_states(self):
        """State indices that are not terminal, in ascending order."""
        return [s for s in self.states if s not in self.terminal_states] #all states that are not in the terminal states set.

    def is_terminal(self, state):
        """Return True if `state` is a terminal state."""
        return state in self.terminal_states

    def to_coords(self, state):
        """Convert a state index into (row, col) grid coordinates."""
        return divmod(state, self.size)

    def to_state(self, row, col):
        """Convert (row, col) grid coordinates into a state index."""
        return row * self.size + col

    # Transition Dynamics
    def step(self, state, action):
        """Apply `action` in `state` and return the result.

        Moves that would leave the grid keep the agent in place. 

        Args:
            state (int): current state index.
            action (int): one of UP, DOWN, LEFT, RIGHT.

        Returns:
            tuple[int, float]: (next_state, reward).
        """
        if not (0 <= state < self.n_states):
            raise ValueError(f"state must be in [0, {self.n_states}), got {state}")
        if action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}, got {action}")

        if self.is_terminal(state):
            return state, 0.0

        row, col = self.to_coords(state)
        d_row, d_col = _ACTION_DELTAS[action]
        new_row, new_col = row + d_row, col + d_col

        # Off-grid move: the agent stays where it is.
        if not (0 <= new_row < self.size and 0 <= new_col < self.size):
            new_row, new_col = row, col

        return self.to_state(new_row, new_col), self.step_reward

    def transitions(self, state, action):
        """Return the full distribution p(s', r | s, a).

        The Bellman equations sum over every possible (s', r) outcome.
        This grid is deterministic, so the list always holds exactly one
        outcome with probability 1. 

        Args:
            state (int): current state index.
            action (int): action index.

        Returns:
            list[tuple[float, int, float]]: (probability, next_state, reward).
        """
        next_state, reward = self.step(state, action)
        return [(1.0, next_state, reward)]

    def __repr__(self):
        return (f"GridWorld(size={self.size}, "
                f"terminal_states={sorted(self.terminal_states)}, "
                f"step_reward={self.step_reward})")
