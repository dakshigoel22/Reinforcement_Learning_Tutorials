"""
Runs the Grid World assignment end to end and produces every output.

  Part 2  Iterative policy evaluation of the uniform random policy
          (gamma = 1.0, theta = 1e-4): iteration count and value table.
  Part 3  Value iteration: optimal value function and optimal policy.
  Part 4  Formatted 4 x 4 tables in the console, plus figures saved to
          figures/:
            policy_evaluation_values.png  V_pi of the random policy
            optimal_values.png            v* from value iteration
            optimal_policy.png            arrows for the optimal policy
            convergence.png               max |delta V| per sweep
            discount_factor.png           effect of gamma on V_pi and v*
  Part 5  Extra runs with other discount factors to support the
          discussion in the report.

Usage:
    python main.py
"""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")  # write files only; no display window needed
import matplotlib.pyplot as plt

from gridworld import GridWorld, ACTIONS, UP, DOWN, LEFT, RIGHT
from policy_evaluation import policy_evaluation, uniform_random_policy
from value_iteration import value_iteration, greedy_policy, policy_to_arrows

GAMMA = 1.0
THETA = 1e-4
EXTRA_GAMMAS = (1.0, 0.9, 0.5)
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")


# ----------------------------------------------------------------------
# Console output (text tables)
# ----------------------------------------------------------------------
def format_value_table(env, V, decimals=2):
    """Return V as a boxed size x size text table."""
    width = 8
    border = "+" + "+".join("-" * width for _ in range(env.size)) + "+"
    lines = [border]
    for row in range(env.size):
        cells = []
        for col in range(env.size):
            value = V[env.to_state(row, col)] + 0.0  # + 0.0 turns -0.0 into 0.0
            cells.append(f"{value:^{width}.{decimals}f}")
        lines.append("|" + "|".join(cells) + "|")
        lines.append(border)
    return "\n".join(lines)


def format_policy_table(env, policy):
    """Return the policy as a boxed size x size table of arrows."""
    width = 8
    labels = policy_to_arrows(env, policy)
    border = "+" + "+".join("-" * width for _ in range(env.size)) + "+"
    lines = [border]
    for row in range(env.size):
        cells = [f"{labels[env.to_state(row, col)]:^{width}}"
                 for col in range(env.size)]
        lines.append("|" + "|".join(cells) + "|")
        lines.append(border)
    return "\n".join(lines)


def print_header(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
def _draw_grid_values(ax, env, V, title, cmap="RdYlGn"):
    """Draw V on `ax` as a heatmap with the value written in each cell."""
    grid = V.reshape(env.size, env.size)
    ax.imshow(grid, cmap=cmap, vmin=grid.min(), vmax=0.0)
    lowest = grid.min() if grid.min() < 0 else -1.0
    for state in env.states:
        row, col = env.to_coords(state)
        label = f"{V[state] + 0.0:.2f}"
        if env.is_terminal(state):
            label = "T\n0.00"
        # White text on the darkest (most negative) cells and the green
        # terminal cells, black text everywhere else.
        dark = env.is_terminal(state) or V[state] / lowest > 0.8
        color = "white" if dark else "black"
        ax.text(col, row, label, ha="center", va="center",
                fontsize=12, fontweight="bold", color=color)
        ax.text(col - 0.42, row - 0.38, str(state), ha="left", va="top",
                fontsize=7, color="lightgray" if dark else "dimgray")
    _style_grid_axes(ax, env)
    ax.set_title(title, fontsize=12)


def _style_grid_axes(ax, env):
    """Draw cell borders and hide tick labels."""
    ax.set_xticks(np.arange(-0.5, env.size, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, env.size, 1), minor=True)
    ax.grid(which="minor", color="black", linewidth=1.5)
    ax.tick_params(which="both", bottom=False, left=False,
                   labelbottom=False, labelleft=False)
    ax.set_xlim(-0.5, env.size - 0.5)
    ax.set_ylim(env.size - 0.5, -0.5)


def plot_value_table(env, V, title, path):
    """Save a single value heatmap to `path`."""
    fig, ax = plt.subplots(figsize=(5, 5))
    _draw_grid_values(ax, env, V, title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_policy(env, policy, V, title, path):
    """Save the policy as arrows drawn from the centre of each cell.

    Every tied optimal action gets its own arrow, so states with more than
    one shortest path show several arrows.
    """
    # Arrow direction on screen (dx, dy). The y axis is inverted, so "up"
    # means a negative dy.
    directions = {UP: (0, -1), DOWN: (0, 1), LEFT: (-1, 0), RIGHT: (1, 0)}
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(V.reshape(env.size, env.size), cmap="RdYlGn",
              vmin=V.min(), vmax=0.0, alpha=0.35)
    for state in env.states:
        row, col = env.to_coords(state)
        if env.is_terminal(state):
            ax.text(col, row, "T", ha="center", va="center",
                    fontsize=22, fontweight="bold")
            continue
        for action in ACTIONS:
            if policy[state, action] > 0:
                dx, dy = directions[action]
                ax.annotate("", xy=(col + 0.36 * dx, row + 0.36 * dy),
                            xytext=(col, row),
                            arrowprops=dict(arrowstyle="-|>", lw=2.2,
                                            color="navy",
                                            mutation_scale=18))
        ax.text(col - 0.42, row - 0.38, str(state), ha="left", va="top",
                fontsize=7, color="dimgray")
    _style_grid_axes(ax, env)
    ax.set_title(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_convergence(pe_deltas, vi_deltas, theta, path):
    """Save max |delta V| per sweep for both algorithms on a log scale."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.semilogy(range(1, len(pe_deltas) + 1), pe_deltas,
                label=f"Policy evaluation, random policy ({len(pe_deltas)} sweeps)")
    # Value iteration's last sweep changes nothing (delta = 0), which a log
    # axis cannot show, so only the non-zero deltas are plotted.
    vi_nonzero = [(i + 1, d) for i, d in enumerate(vi_deltas) if d > 0]
    ax.semilogy(*zip(*vi_nonzero), marker="o",
                label=f"Value iteration ({len(vi_deltas)} sweeps)")
    ax.axhline(theta, color="gray", linestyle="--", label=f"θ = {theta:g}")
    ax.set_xlabel("Sweep (iteration)")
    ax.set_ylabel("max$_s$ |V$_{k+1}$(s) − V$_k$(s)|")
    ax.set_title("Convergence of the Bellman updates (γ = 1)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_discount_comparison(env, results, path):
    """Save a 2 x len(gammas) panel: V_pi (top row) and v* (bottom row)."""
    gammas = list(results)
    fig, axes = plt.subplots(2, len(gammas), figsize=(4 * len(gammas), 8.2))
    for j, gamma in enumerate(gammas):
        r = results[gamma]
        _draw_grid_values(axes[0, j], env, r["V_pi"],
                          f"Random policy, γ = {gamma}\n({r['pe_iter']} sweeps)")
        _draw_grid_values(axes[1, j], env, r["V_star"],
                          f"Optimal v*, γ = {gamma}\n({r['vi_iter']} sweeps)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    env = GridWorld(size=4)

    print_header("Grid World environment")
    print(env)
    print(f"Terminal states     : {sorted(env.terminal_states)}")
    print(f"Non-terminal states : {env.non_terminal_states}")
    print(f"gamma = {GAMMA}, theta = {THETA:g}")

    # ---- Part 2: policy evaluation of the uniform random policy -------
    random_policy = uniform_random_policy(env)
    V_pi, pe_iter, pe_deltas = policy_evaluation(
        env, random_policy, gamma=GAMMA, theta=THETA)

    print_header("Part 2 - Iterative policy evaluation (uniform random policy)")
    print(f"Iterations until convergence : {pe_iter}")
    print(f"Final max |delta V|          : {pe_deltas[-1]:.3e}")
    print("\nValue table V_pi:")
    print(format_value_table(env, V_pi))

    # ---- Part 3: value iteration --------------------------------------
    V_star, vi_iter, vi_deltas = value_iteration(env, gamma=GAMMA, theta=THETA)
    optimal_policy = greedy_policy(env, V_star, gamma=GAMMA)

    print_header("Part 3 - Value iteration (Bellman optimality)")
    print(f"Iterations until convergence : {vi_iter}")
    print("\nOptimal value table v*:")
    print(format_value_table(env, V_star))
    print("\nOptimal policy (tied optimal actions shown together):")
    print(format_policy_table(env, optimal_policy))

    # Being greedy with respect to V_pi of the random policy already gives
    # the optimal policy here (one step of policy improvement).
    greedy_from_random = greedy_policy(env, V_pi, gamma=GAMMA, tol=1e-3)
    print("\nGreedy policy w.r.t. V_pi of the random policy:")
    print(format_policy_table(env, greedy_from_random))
    # It may keep only some of the tied optimal actions (e.g. state 6), so
    # the check is that every action it picks is also optimal.
    subset = np.all((greedy_from_random > 0) <= (optimal_policy > 0))
    print(f"Every greedy action is optimal (policy is optimal): {subset}")

    # ---- Part 5 support: other discount factors -----------------------
    print_header("Part 5 - Effect of the discount factor")
    discount_results = {}
    for gamma in EXTRA_GAMMAS:
        V_g, it_g, _ = policy_evaluation(env, random_policy, gamma=gamma, theta=THETA)
        Vs_g, its_g, _ = value_iteration(env, gamma=gamma, theta=THETA)
        pol_g = greedy_policy(env, Vs_g, gamma=gamma)
        discount_results[gamma] = dict(V_pi=V_g, pe_iter=it_g,
                                       V_star=Vs_g, vi_iter=its_g,
                                       policy=pol_g)
        same_policy = np.array_equal(pol_g > 0, optimal_policy > 0)
        print(f"\ngamma = {gamma}: policy evaluation {it_g} sweeps, "
              f"value iteration {its_g} sweeps, "
              f"optimal policy unchanged: {same_policy}")
        print("V_pi (random policy):")
        print(format_value_table(env, V_g))
        print("v* (optimal):")
        print(format_value_table(env, Vs_g))

    # ---- Part 4: figures ----------------------------------------------
    plot_value_table(env, V_pi,
                     f"Random-policy values Vπ (γ = {GAMMA}, {pe_iter} sweeps)",
                     os.path.join(FIG_DIR, "policy_evaluation_values.png"))
    plot_value_table(env, V_star,
                     f"Optimal values v* (γ = {GAMMA}, {vi_iter} sweeps)",
                     os.path.join(FIG_DIR, "optimal_values.png"))
    plot_policy(env, optimal_policy, V_star, "Optimal policy π*",
                os.path.join(FIG_DIR, "optimal_policy.png"))
    plot_convergence(pe_deltas, vi_deltas, THETA,
                     os.path.join(FIG_DIR, "convergence.png"))
    plot_discount_comparison(env, discount_results,
                             os.path.join(FIG_DIR, "discount_factor.png"))
    print_header("Figures")
    print(f"Saved to {FIG_DIR}/")


if __name__ == "__main__":
    main()
