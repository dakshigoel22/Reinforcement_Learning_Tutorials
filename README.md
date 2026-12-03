# Reinforcement Learning Tutorials

Small, self-contained implementations of core RL algorithms from Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.). Each folder has a tutorial `README.md` (topics, background, task, results, observations), the code, and the figures.

| # | Tutorial | Book chapter | Algorithms |
|---|---|---|---|
| 01 | [Multi-armed bandits](01_multi_armed_bandits/) | Ch. 2 | greedy, ε-greedy, sample averages |
| 02 | [Dynamic programming](02_dynamic_programming/) | Ch. 4 | iterative policy evaluation, value iteration |
| 03 | [Off-policy Monte Carlo](03_off_policy_monte_carlo/) | Ch. 5 | ordinary and weighted importance sampling |
| 04 | [Dyna-Q and Dyna-Q+](04_dyna_q_planning/) | Ch. 8 | model-based planning, exploration bonus |
| 05 | [Average-reward actor-critic](05_average_reward_actor_critic/) | Ch. 10, 13 | differential TD, softmax policy gradient |

## Running

```bash
pip install numpy matplotlib          # tutorials 01-04
pip install torch gymnasium           # tutorial 05 as well
cd 01_multi_armed_bandits/code && python experiment.py
```

Each tutorial lists its own run command. Run scripts from inside that tutorial's `code/` folder.
