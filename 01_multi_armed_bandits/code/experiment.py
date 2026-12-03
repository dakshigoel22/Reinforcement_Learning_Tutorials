"""
Runs the K-Armed Bandit experiments and produces the two required plots:
  1. Average Reward vs Time Step
  2. Percentage of Optimal Action Selection vs Time Step

Compares four agent configurations:
  - Greedy (epsilon = 0.0), evaluated two ways for Part 2/Part 3:
      * GreedyAgent (dedicated class, Part 2)
      * EpsilonGreedyAgent with epsilon = 0.0 (Part 3, sanity check that
        it matches the dedicated greedy agent)
  - Epsilon-Greedy, epsilon = 0.01
  - Epsilon-Greedy, epsilon = 0.10

Each configuration is run for 1,000 time steps and averaged over 200
independent runs (each run gets a freshly-sampled bandit problem, matching
the standard 10-armed testbed protocol from Sutton & Barto).
"""

import numpy as np
import matplotlib.pyplot as plt

from bandit import KArmedBandit
from agents import GreedyAgent, EpsilonGreedyAgent

K = 10
STEPS = 1000
RUNS = 200
SEED = 42


def run_experiment(agent_factory, steps=STEPS, runs=RUNS, k=K, base_seed=SEED):
    """Run `runs` independent trials of `steps` steps each.

    Args:
        agent_factory: callable(seed) -> agent instance with
            select_action() and update(action, reward) methods.
        steps (int): number of time steps per run.
        runs (int): number of independent runs to average over.
        k (int): number of arms.
        base_seed (int): base seed; each run uses a derived, distinct seed
            so bandit problems and agent tie-breaking are reproducible.

    Returns:
        avg_rewards (np.ndarray): shape (steps,), reward averaged over runs.
        pct_optimal (np.ndarray): shape (steps,), % optimal-action picks
            averaged over runs (values in [0, 100]).
    """
    rewards = np.zeros((runs, steps))
    optimal_hits = np.zeros((runs, steps))

    for run_idx in range(runs):
        bandit_seed = base_seed + run_idx
        agent_seed = base_seed + 10_000 + run_idx

        bandit = KArmedBandit(k=k, seed=bandit_seed)
        agent = agent_factory(agent_seed)
        optimal_action = bandit.optimal_action()

        for t in range(steps):
            action = agent.select_action()
            reward = bandit.step(action)
            agent.update(action, reward)

            rewards[run_idx, t] = reward
            optimal_hits[run_idx, t] = 1.0 if action == optimal_action else 0.0

    avg_rewards = rewards.mean(axis=0)
    pct_optimal = optimal_hits.mean(axis=0) * 100.0
    return avg_rewards, pct_optimal


def main():
    configs = [
        ("Greedy (eps=0.0)", lambda seed: GreedyAgent(k=K, seed=seed)),
        ("eps-Greedy (eps=0.01)", lambda seed: EpsilonGreedyAgent(k=K, epsilon=0.01, seed=seed)),
        ("eps-Greedy (eps=0.10)", lambda seed: EpsilonGreedyAgent(k=K, epsilon=0.10, seed=seed)),
    ]

    results = {}
    for name, factory in configs:
        print(f"Running: {name} ...")
        avg_rewards, pct_optimal = run_experiment(factory)
        results[name] = (avg_rewards, pct_optimal)
        print(
            f"  Final avg reward (last 100 steps): {avg_rewards[-100:].mean():.4f} | "
            f"Final %% optimal (last 100 steps): {pct_optimal[-100:].mean():.2f}%"
        )

    # --- Sanity check: EpsilonGreedyAgent(epsilon=0.0) should match GreedyAgent ---
    print("Running: eps-Greedy (eps=0.0) sanity check ...")
    sanity_rewards, sanity_optimal = run_experiment(
        lambda seed: EpsilonGreedyAgent(k=K, epsilon=0.0, seed=seed)
    )
    print(
        f"  Final avg reward (last 100 steps): {sanity_rewards[-100:].mean():.4f} | "
        f"Final %% optimal (last 100 steps): {sanity_optimal[-100:].mean():.2f}%"
    )

    # --- Plot 1: Average Reward vs Time Step ---
    plt.figure(figsize=(9, 5.5))
    colors = {"Greedy (eps=0.0)": "tab:red",
              "eps-Greedy (eps=0.01)": "tab:green",
              "eps-Greedy (eps=0.10)": "tab:blue"}
    for name, (avg_rewards, _) in results.items():
        plt.plot(avg_rewards, label=name, color=colors[name], linewidth=1.3)
    plt.xlabel("Time Step")
    plt.ylabel("Average Reward")
    plt.title(f"Average Reward vs Time Step ({RUNS} runs, {K}-armed testbed)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("average_reward.png", dpi=150)
    plt.close()

    # --- Plot 2: % Optimal Action vs Time Step ---
    plt.figure(figsize=(9, 5.5))
    for name, (_, pct_optimal) in results.items():
        plt.plot(pct_optimal, label=name, color=colors[name], linewidth=1.3)
    plt.xlabel("Time Step")
    plt.ylabel("% Optimal Action")
    plt.title(f"Optimal Action Percentage vs Time Step ({RUNS} runs, {K}-armed testbed)")
    plt.ylim(0, 100)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("optimal_action_pct.png", dpi=150)
    plt.close()

    print("\nSaved plots: average_reward.png, optimal_action_pct.png")

    # Save raw numeric results for the report / further analysis
    np.savez(
        "results.npz",
        **{f"{name}_reward": arr[0] for name, arr in results.items()},
        **{f"{name}_optimal": arr[1] for name, arr in results.items()},
    )
    print("Saved raw results: results.npz")


if __name__ == "__main__":
    main()