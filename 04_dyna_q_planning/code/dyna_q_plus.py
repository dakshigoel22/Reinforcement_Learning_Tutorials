"""
Dyna-Q+ Implementation (20 points)

Dyna-Q+ (Sutton & Barto, 2018, Section 8.3) is Dyna-Q with an exploration
bonus. For every state-action pair the agent remembers the time step at
which it last executed it, so tau = (current step) - (last step executed).
During planning only, the simulated reward is

        R + kappa * sqrt(tau),        kappa = 0.001

so pairs that have not been tried for a long time look more and more
valuable in the Q-table, and the epsilon-greedy policy is eventually
drawn back to them to check whether the world has changed. Real-step
updates and action selection are the same as in Dyna-Q.

Model initialisation (S&B Example 8.3 footnote): the first time the agent
visits a state s, all four actions from s are added to the model as if
they had been tried at time 0 and led back to s with reward 0. Their
bonus therefore grows from the start of the run until the action is
really executed, at which point the entry is overwritten with the real
transition. Without this, actions never tried would never be planned
over and would never get a bonus. Dyna-Q does not do this.
"""

import math

from dyna_q import DynaQAgent

KAPPA = 0.001  # exploration bonus constant


class DynaQPlusAgent(DynaQAgent):
    """Dyna-Q+ agent: Dyna-Q plus a kappa * sqrt(tau) bonus in planning.

    Attributes (in addition to DynaQAgent's):
        kappa (float): exploration bonus constant.
        last_tried (dict): (state, action) -> time step it was last
            executed for real (0 for the initial fake entries).
        visited_states (set): states whose four actions are already in
            the model.
    """

    def __init__(self, n_rows, n_cols, kappa=KAPPA, **kwargs):
        """Create a Dyna-Q+ agent.

        Args:
            n_rows (int): number of maze rows.
            n_cols (int): number of maze columns.
            kappa (float): exploration bonus constant. Default 0.001.
            **kwargs: passed on to DynaQAgent (gamma, alpha, epsilon,
                planning_steps, rng, ...).
        """
        super().__init__(n_rows, n_cols, **kwargs)
        self.kappa = kappa
        self.last_tried = {}
        self.visited_states = set()

    def _add_model_entry(self, key, reward, next_state, terminal, time_step):
        """Store Model(key) and the time it was last executed."""
        if key not in self.model:
            self._model_keys.append(key)
        self.model[key] = (reward, next_state, terminal)
        self.last_tried[key] = time_step

    def update_model(self, state, action, reward, next_state, terminal, time_step):
        """Model learning with the Dyna-Q+ initialisation and tau tracking.

        On the first visit to `state`, every action from it is added as a
        self-loop with reward 0, last tried at time 0. Then the real
        outcome of (state, action) overwrites its entry and its last-tried
        time is set to the current step (tau resets to 0).
        """
        if state not in self.visited_states:
            self.visited_states.add(state)
            for a in range(self.n_actions):
                self._add_model_entry((state, a), 0.0, state, False, 0)

        self._add_model_entry((state, action), reward, next_state, terminal, time_step)

    def planning_reward(self, state, action, reward, time_step):
        """Model reward plus the exploration bonus kappa * sqrt(tau)."""
        tau = time_step - self.last_tried[(state, action)]
        return reward + self.kappa * math.sqrt(tau)
