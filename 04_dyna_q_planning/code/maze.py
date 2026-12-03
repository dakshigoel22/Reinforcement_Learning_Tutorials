"""
Maze Environment – the changing "shortcut maze" (15 points)

A 6 x 9 grid world (0-indexed, row 0 at the top):

         0   1   2   3   4   5   6   7   8
     0   .   .   .   .   .   .   .   .   G
     1   .   .   .   .   .   .   .   .   .
     2   .   .   .   .   .   .   .   .   .
     3   .   #   #   #   #   #   #   #   #     <- before step 500
     4   .   .   .   .   .   .   .   .   .
     5   .   .   .   S   .   .   .   .   .

  - Start state S = (5, 3), goal state G = (0, 8).
  - Four deterministic actions: Up, Down, Left, Right.
  - A move into a wall or off the grid leaves the agent where it is.
  - Reward is +1 for the transition into G and 0 for every other
    transition. Reaching G ends the episode and the agent is sent back
    to S.
  - Before step 500 the wall covers columns 1-8 of row 3, so the only
    way through is column 0 (the long path).
  - After step 500 the wall covers columns 1-7 only, so column 8 opens
    as a shortcut. Column 0 stays open.

This file only describes the environment (states, actions, dynamics,
rewards); the agents live in dyna_q.py and dyna_q_plus.py.
"""

# Action indices. The order is fixed so that Q-tables and models all
# refer to the same action by the same index.
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTIONS = (UP, DOWN, LEFT, RIGHT)
ACTION_NAMES = ("Up", "Down", "Left", "Right")

# (row delta, column delta) for each action, indexed by action.
_ACTION_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))

N_ROWS = 6
N_COLS = 9
START_STATE = (5, 3)
GOAL_STATE = (0, 8)
GOAL_REWARD = 1.0
CHANGE_STEP = 500  # the shortcut opens after this many time steps

# Wall cells before and after the change.
WALLS_BEFORE = frozenset((3, col) for col in range(1, 9))  # (3,1) .. (3,8)
WALLS_AFTER = frozenset((3, col) for col in range(1, 8))   # (3,1) .. (3,7)


class ShortcutMaze:
    """The 6 x 9 maze whose wall shortens at CHANGE_STEP, opening a shortcut.

    States are (row, col) tuples. The environment keeps track of the
    agent's current position and of the total number of time steps taken,
    so that it can switch to the new wall layout on its own.

    Attributes:
        n_rows (int): number of rows (6).
        n_cols (int): number of columns (9).
        n_actions (int): number of actions (4).
        start_state (tuple[int, int]): S = (5, 3).
        goal_state (tuple[int, int]): G = (0, 8).
        change_step (int): time step after which the shortcut opens.
        walls (frozenset[tuple[int, int]]): current wall cells.
        time_step (int): number of steps taken so far in this run.
        state (tuple[int, int]): the agent's current position.
    """

    def __init__(self, change_step=CHANGE_STEP):
        """Build the maze in its initial (no shortcut) layout.

        Args:
            change_step (int): number of time steps after which the wall
                shortens and the shortcut opens. Default 500.
        """
        self.n_rows = N_ROWS
        self.n_cols = N_COLS
        self.n_actions = len(ACTIONS)
        self.start_state = START_STATE
        self.goal_state = GOAL_STATE
        self.change_step = change_step
        self.walls = WALLS_BEFORE
        self.time_step = 0
        self.state = self.start_state

    # State space
    def is_terminal(self, state):
        """Return True if `state` is the goal (end of an episode)."""
        return state == self.goal_state

    def is_blocked(self, state):
        """Return True if `state` is off the grid or a wall cell."""
        row, col = state
        if not (0 <= row < self.n_rows and 0 <= col < self.n_cols):
            return True
        return state in self.walls

    @property
    def shortcut_open(self):
        """True once the wall has shortened (column 8 of row 3 is open)."""
        return self.walls is WALLS_AFTER

    def reset(self):
        """Put the agent back at the start state and return it."""
        self.state = self.start_state
        return self.state

    # Transition Dynamics
    def next_state_and_reward(self, state, action):
        """Deterministic dynamics for the current wall layout.

        Args:
            state (tuple[int, int]): current (row, col).
            action (int): one of UP, DOWN, LEFT, RIGHT.

        Returns:
            tuple[tuple[int, int], float]: (next_state, reward).
        """
        if action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}, got {action}")

        d_row, d_col = _ACTION_DELTAS[action]
        candidate = (state[0] + d_row, state[1] + d_col)

        # Wall or off-grid move: the agent stays where it is.
        next_state = state if self.is_blocked(candidate) else candidate
        reward = GOAL_REWARD if next_state == self.goal_state else 0.0
        return next_state, reward

    def step(self, action):
        """Take `action` from the current state and advance one time step.

        After the move the step counter is incremented, and once it reaches
        `change_step` the wall is shortened so every later step sees the
        shortcut. If the goal is reached the agent is reset to S, but the
        returned next_state is still G so the agent can learn that the
        transition was terminal.

        Args:
            action (int): one of UP, DOWN, LEFT, RIGHT.

        Returns:
            tuple[tuple[int, int], float, bool]:
                (next_state, reward, episode_done).
        """
        next_state, reward = self.next_state_and_reward(self.state, action)
        done = self.is_terminal(next_state)
        self.state = self.start_state if done else next_state

        self.time_step += 1
        if self.time_step == self.change_step:
            self.walls = WALLS_AFTER  # open the shortcut at column 8

        return next_state, reward, done

    def render(self):
        """Return the current layout as text (# wall, S start, G goal, A agent)."""
        lines = []
        for row in range(self.n_rows):
            cells = []
            for col in range(self.n_cols):
                cell = (row, col)
                if cell in self.walls:
                    cells.append("#")
                elif cell == self.state:
                    cells.append("A")
                elif cell == self.goal_state:
                    cells.append("G")
                elif cell == self.start_state:
                    cells.append("S")
                else:
                    cells.append(".")
            lines.append(" ".join(cells))
        return "\n".join(lines)

    def __repr__(self):
        return (f"ShortcutMaze(time_step={self.time_step}, "
                f"shortcut_open={self.shortcut_open})")
