"""
Part 2 – Bellman Policy Evaluation (35 points)
Using the Bellman expectation equation,
V(s) = Σₐ π(a|s) Σ_{s',r} p(s',r|s,a)[r + γV(s')]
implement iterative policy evaluation to estimate the value function for every
state.
Requirements:
 Initialize all state values to zero.
 Update all non-terminal states repeatedly.
 Continue iterating until the maximum change between successive
iterations is less than
Display:
 Number of iterations until convergence.
 Final value table.

Iterative policy evaluation using the Bellman expectation equation.

For a fixed policy pi, the state-value function v_pi satisfies

Iterative policy evaluation turns this equation into an update rule. It
starts from V = 0 and sweeps over every non-terminal state again and
again, replacing V(s) with the right-hand side, until the largest change
in one sweep is below a threshold theta.

The update is synchronous: every state in a sweep is updated from the
previous sweep's values, so each "iteration" is one clean application of
the Bellman expectation operator.
"""

import numpy as np

from gridworld import ACTIONS


def uniform_random_policy(env):
    """Build the equiprobable random policy pi(a|s) = 1 / |A|.

    Args:
        env (GridWorld): the environment.

    Returns:
        np.ndarray: shape (n_states, n_actions); row s is pi(. | s).
    """
    return np.full((env.n_states, env.n_actions), 1.0 / env.n_actions)


def expected_update(env, V, state, policy, gamma):
    """ Bellman expectation equation for one state.

    Args:
        env (GridWorld): the environment.
        V (np.ndarray): current value estimates, shape (n_states,).
        state (int): the state to back up.
        policy (np.ndarray): pi(a|s), shape (n_states, n_actions).
        gamma (float): discount factor.

    Returns:
        float: sum_a pi(a|s) sum_{s',r} p(s',r|s,a) [r + gamma V(s')].
    """
    value = 0.0 
    for action in ACTIONS:
        action_prob = policy[state, action] #probability of taking the action in the given state according to the policy    
        if action_prob == 0.0: 
            continue
        for prob, next_state, reward in env.transitions(state, action):
            value += action_prob * prob * (reward + gamma * V[next_state])
    return value


def policy_evaluation(env, policy=None, gamma=1.0, theta=1e-4,
                      max_iterations=100_000):
    """Estimate v_pi with iterative policy evaluation.

    Args:
        env (GridWorld): the environment.
        policy (np.ndarray, optional): pi(a|s), shape (n_states,
            n_actions). Defaults to the uniform random policy.
        gamma (float): discount factor. Default 1.0.
        theta (float): stop once max_s |V_new(s) - V_old(s)| < theta.
            Default 1e-4.
        max_iterations (int): safety cap on the number of sweeps.

    Returns:
        tuple[np.ndarray, int, list[float]]:
            V: converged values, shape (n_states,).
            iterations: number of sweeps until convergence.
            deltas: max |change| recorded after each sweep (useful for
                plotting convergence).
    """
    if policy is None:
        policy = uniform_random_policy(env)

    # Requirement: initialise every state value to zero. Terminal states
    # are never updated, so they keep the value 0.
    V = np.zeros(env.n_states)
    deltas = []

    for iteration in range(1, max_iterations + 1):
        # Synchronous update: read only from a frozen copy of the previous
        # sweep's values.
        V_old = V.copy()
        delta = 0.0

        for state in env.non_terminal_states:
            previous = V[state]
            V[state] = expected_update(env, V_old, state, policy, gamma)
            delta = max(delta, abs(V[state] - previous)) #maximum change between successive iterations

        deltas.append(delta)
        if delta < theta: #Update till the maximum change between successive iterations is less than theta
            return V, iteration, deltas

    raise RuntimeError(
        f"Policy evaluation did not converge within {max_iterations} "
        f"iterations (last delta = {deltas[-1]:.3e})."
    )


if __name__ == "__main__":
    # Quick standalone check; main.py produces the full formatted output.
    from gridworld import GridWorld

    grid = GridWorld()
    values, n_iter, _ = policy_evaluation(grid)
    print(f"Converged in {n_iter} iterations")
    print(np.round(values.reshape(grid.size, grid.size), 2))



####OUTPUT######
''' 

1. Number of iterations until convergence : 173

2. Final value table : 
+--------+--------+--------+--------+
|  0.00  | -14.00 | -20.00 | -22.00 |
+--------+--------+--------+--------+
| -14.00 | -18.00 | -20.00 | -20.00 |
+--------+--------+--------+--------+
| -20.00 | -20.00 | -18.00 | -14.00 |
+--------+--------+--------+--------+
| -22.00 | -20.00 | -14.00 |  0.00  |
+--------+--------+--------+--------+
'''