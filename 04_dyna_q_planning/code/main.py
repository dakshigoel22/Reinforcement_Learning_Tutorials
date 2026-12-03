"""
Dyna-Q vs. Dyna-Q+ in a Changing Maze: runs the experiment end to end.

  Experimental Evaluation  Both agents run for 3000 time steps in the
          same shortcut maze (shortcut opens after step 500), with the
          same hyperparameters and the same random seeds. This is
          repeated NUM_RUNS times and the cumulative reward is averaged.
  Results Visualization    Mean cumulative reward vs. time step for both
          agents, with the maze change marked, saved to
          figures/cumulative_reward.png.
  Analysis                 Console summary (cumulative reward at several
          steps, reward rate before/after the change, how many runs found
          the shortcut and when), used to check the expected results.

Usage:
    python main.py
"""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")  # write files only; no display window needed
import matplotlib.pyplot as plt

from maze import ShortcutMaze, CHANGE_STEP
from dyna_q import DynaQAgent, GAMMA, ALPHA, EPSILON, PLANNING_STEPS
from dyna_q_plus import DynaQPlusAgent, KAPPA

NUM_STEPS = 3000      # real time steps per run
NUM_RUNS = 30         # independent runs averaged for the plot
SEED = 0              # run i uses seed SEED + i for both agents
SHORTCUT_CELL = (3, 8)  # the wall cell that opens after the change
REPORT_STEPS = (500, 1000, 1500, 2000, 2500, 3000)
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")

AGENTS = {
    "Dyna-Q": DynaQAgent,
    "Dyna-Q+": DynaQPlusAgent,
}


# ----------------------------------------------------------------------
# Experiment
# ----------------------------------------------------------------------
def run_agent(agent_class, seed, num_steps=NUM_STEPS):
    """Run one agent for `num_steps` real steps in a fresh maze.

    Args:
        agent_class (type): DynaQAgent or DynaQPlusAgent.
        seed (int): seed of the agent's random generator.
        num_steps (int): number of real time steps.

    Returns:
        tuple[np.ndarray, int | None]:
            cumulative reward after each step (length num_steps), and the
            first step at which the agent moved through the shortcut cell
            (None if it never did).
    """
    env = ShortcutMaze()
    agent = agent_class(env.n_rows, env.n_cols, gamma=GAMMA, alpha=ALPHA,
                        epsilon=EPSILON, planning_steps=PLANNING_STEPS,
                        rng=np.random.default_rng(seed))

    cumulative_reward = np.zeros(num_steps)
    total = 0.0
    shortcut_step = None
    state = env.reset()

    for t in range(1, num_steps + 1):
        action = agent.select_action(state)
        next_state, reward, done = env.step(action)
        agent.learn(state, action, reward, next_state, done, t)

        total += reward
        cumulative_reward[t - 1] = total
        if shortcut_step is None and next_state == SHORTCUT_CELL:
            shortcut_step = t

        # After reaching G the environment has already moved the agent to S.
        state = env.state

    return cumulative_reward, shortcut_step


def run_experiment(num_runs=NUM_RUNS, num_steps=NUM_STEPS, seed=SEED):
    """Run every agent `num_runs` times under identical conditions.

    Returns:
        dict[str, dict]: per agent name, "curves" (num_runs x num_steps
        cumulative rewards) and "shortcut_steps" (list, None = never).
    """
    results = {}
    for name, agent_class in AGENTS.items():
        curves = np.zeros((num_runs, num_steps))
        shortcut_steps = []
        for run in range(num_runs):
            curves[run], step = run_agent(agent_class, seed + run, num_steps)
            shortcut_steps.append(step)
        results[name] = {"curves": curves, "shortcut_steps": shortcut_steps}
    return results


# ----------------------------------------------------------------------
# Console output
# ----------------------------------------------------------------------
def print_summary(results):
    """Print the numbers used to check the expected results."""
    print(f"Runs: {NUM_RUNS}, steps per run: {NUM_STEPS}, "
          f"maze changes after step {CHANGE_STEP}, seed: {SEED}")
    print(f"gamma = {GAMMA}, alpha = {ALPHA}, epsilon = {EPSILON}, "
          f"n = {PLANNING_STEPS}, kappa = {KAPPA}")
    print()

    names = list(results)
    header = "Step | " + " | ".join(f"{name:>9}" for name in names)
    print("Mean cumulative reward")
    print(header)
    print("-" * len(header))
    for step in REPORT_STEPS:
        row = " | ".join(f"{results[name]['curves'][:, step - 1].mean():9.2f}"
                         for name in names)
        print(f"{step:4d} | {row}")
    print()

    # Reward per 100 steps = episodes completed per 100 steps.
    windows = ((CHANGE_STEP - 200, CHANGE_STEP),
               (CHANGE_STEP, CHANGE_STEP + 500),
               (NUM_STEPS - 500, NUM_STEPS))
    print("Mean reward per 100 steps (episodes completed per 100 steps)")
    for name in names:
        curves = results[name]["curves"]
        rates = []
        for start, end in windows:
            gained = curves[:, end - 1] - curves[:, start - 1]
            rates.append(100.0 * gained.mean() / (end - start))
        text = ", ".join(f"steps {s}-{e}: {r:.2f}"
                         for (s, e), r in zip(windows, rates))
        print(f"  {name:8s} {text}")
    print()

    print(f"Runs that moved through the shortcut cell {SHORTCUT_CELL}")
    for name in names:
        steps = [s for s in results[name]["shortcut_steps"] if s is not None]
        line = f"  {name:8s} {len(steps):2d} / {NUM_RUNS}"
        if steps:
            line += (f", first use: median step {np.median(steps):.0f} "
                     f"({np.median(steps) - CHANGE_STEP:.0f} steps after the change)")
        print(line)


# ----------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------
def plot_cumulative_reward(results, path):
    """Plot mean cumulative reward vs. time step with a +/- 1 SE band."""
    steps = np.arange(1, NUM_STEPS + 1)
    fig, ax = plt.subplots(figsize=(8, 5))

    for name, color in zip(results, ("tab:blue", "tab:red")):
        curves = results[name]["curves"]
        mean = curves.mean(axis=0)
        se = curves.std(axis=0, ddof=1) / np.sqrt(curves.shape[0])
        ax.plot(steps, mean, color=color, label=name)
        ax.fill_between(steps, mean - se, mean + se, color=color, alpha=0.2)

    ax.axvline(CHANGE_STEP, color="gray", linestyle="--",
               label=f"Shortcut opens (step {CHANGE_STEP})")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Cumulative reward")
    ax.set_title(f"Dyna-Q vs. Dyna-Q+ in the shortcut maze "
                 f"(n = {PLANNING_STEPS}, mean of {NUM_RUNS} runs, ±1 SE)")
    ax.set_xlim(0, NUM_STEPS)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    results = run_experiment()
    print_summary(results)

    path = os.path.join(FIG_DIR, "cumulative_reward.png")
    plot_cumulative_reward(results, path)
    print()
    print(f"Plot saved to {path}")


if __name__ == "__main__":
    main()
