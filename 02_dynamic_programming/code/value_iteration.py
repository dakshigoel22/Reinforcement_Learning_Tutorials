"""
Part 3 – Value Iteration (25 points)
Replace the Bellman expectation update with the Bellman optimality equation,
V(s) = maxₐ Σ_{s',r} p(s',r|s,a)[r + γV(s')]
After convergence:
1. Compute the optimal value function.
2. Derive the corresponding optimal policy.
3. Represent the policy using arrows ( , , , ) or text labels.


Repeating this update converges to the optimal value function v*. The
optimal policy then comes from acting greedily with respect to v*:

    pi*(s) = argmax_a sum_{s', r} p(s', r | s, a) * [r + gamma * v*(s')]

In this Grid World several actions are often equally good. The
policy helpers therefore return every action that ties for the maximum,
not just the first one.
"""

import numpy as np

from gridworld import ACTIONS, ACTION_ARROWS


def action_values(env, V, state, gamma):
    """One-step lookahead: q(s, a) for every action under values V.

    Args:
        env (GridWorld): the environment.
        V (np.ndarray): value estimates, shape (n_states,).
        state (int): the state to evaluate.
        gamma (float): discount factor.

    Returns:
        np.ndarray: shape (n_actions,), where entry a is
            sum_{s',r} p(s',r|s,a) [r + gamma V(s')].
    """
    q = np.zeros(env.n_actions)
    for action in ACTIONS:
        for prob, next_state, reward in env.transitions(state, action):
            q[action] += prob * (reward + gamma * V[next_state])
    return q


def value_iteration(env, gamma=1.0, theta=1e-4, max_iterations=100_000):
    """Compute the optimal value function v* with value iteration.

    Args:
        env (GridWorld): the environment.
        gamma (float): discount factor. Default 1.0.
        theta (float): stop once max_s |V_new(s) - V_old(s)| < theta.
        max_iterations (int): safety cap on the number of sweeps.

    Returns:
        tuple[np.ndarray, int, list[float]]:
            V: optimal values, shape (n_states,).
            iterations: number of sweeps until convergence.
            deltas: max |change| recorded after each sweep.
    """
    V = np.zeros(env.n_states)
    deltas = []

    for iteration in range(1, max_iterations + 1):
        # Synchronous update from a frozen copy of the previous sweep.
        V_old = V.copy()
        delta = 0.0

        for state in env.non_terminal_states:
            previous = V[state]
            # Bellman optimality backup: best one-step lookahead value.
            V[state] = np.max(action_values(env, V_old, state, gamma))
            delta = max(delta, abs(V[state] - previous))

        deltas.append(delta)
        if delta < theta: 
            return V, iteration, deltas

    raise RuntimeError(
        f"Value iteration did not converge within {max_iterations} "
        f"iterations (last delta = {deltas[-1]:.3e})."
    )


def greedy_policy(env, V, gamma=1.0, tol=1e-6):
    """Derive the greedy (optimal, if V = v*) policy from values V.

    Args:
        env (GridWorld): the environment.
        V (np.ndarray): value function, shape (n_states,).
        gamma (float): discount factor used for the lookahead.
        tol (float): tolerance for deciding that two actions tie.

    Returns:
        np.ndarray: stochastic policy, shape (n_states, n_actions).
    """
    policy = np.zeros((env.n_states, env.n_actions))
    for state in env.non_terminal_states:
        q = action_values(env, V, state, gamma)
        best = np.flatnonzero(q >= q.max() - tol)
        policy[state, best] = 1.0 / len(best)
    return policy


def policy_to_arrows(env, policy):
    """Turn a policy into one arrow string per state.

    Tied optimal actions are joined together, e.g. "↑←". Terminal states
    are labelled "T".

    Args:
        env (GridWorld): the environment.
        policy (np.ndarray): shape (n_states, n_actions).

    Returns:
        list[str]: one label per state, in state order.
    """
    labels = []
    for state in env.states:
        if env.is_terminal(state):
            labels.append("T")
        else:
            labels.append("".join(ACTION_ARROWS[a] for a in ACTIONS
                                  if policy[state, a] > 0))
    return labels


if __name__ == "__main__":
    # check
    from gridworld import GridWorld

    grid = GridWorld()
    values, n_iter, _ = value_iteration(grid)
    print(f"Converged in {n_iter} iterations")
    print(np.round(values.reshape(grid.size, grid.size), 2))
    arrows = policy_to_arrows(grid, greedy_policy(grid, values))
    for r in range(grid.size):
        print(" ".join(f"{a:^4}" for a in arrows[r * grid.size:(r + 1) * grid.size]))


''' 
OUTPUT : 

1. Converged in 4 iterations
2. Final value table : 
+--------+--------+--------+--------+
|  0.00  | -1.00  | -2.00  | -3.00  |
+--------+--------+--------+--------+
| -1.00  | -2.00  | -3.00  | -2.00  |
+--------+--------+--------+--------+
| -2.00  | -3.00  | -2.00  | -1.00  |
+--------+--------+--------+--------+
| -3.00  | -2.00  | -1.00  |  0.00  |
+--------+--------+--------+--------+
3. Optimal policy :

 T    ←    ←    ↓←
 ↑    ↑←  ↑↓←→  ↓
 ↑   ↑↓←→  ↓→   ↓
 ↑→   →    →    T
 
 '''
