# 01 · Multi-Armed Bandits: Greedy vs ε-Greedy

*Sutton & Barto, Chapter 2 (Multi-armed Bandits), the "10-armed testbed".*

## Topics covered

- The exploration–exploitation trade-off
- Action-value estimation with the sample-average method
- Greedy action selection
- ε-greedy action selection
- Incremental update rule and random tie-breaking
- Evaluating RL agents by averaging over many independent runs

## Background

A **k-armed bandit** is the simplest RL problem: there is a single state, `k` actions (arms), and each action returns a random reward. The goal is to maximise total reward over time. The true value of an action is `q*(a) = E[R | A = a]`, which the agent does not know and must estimate.

**Sample-average estimate.** After `N(a)` pulls of arm `a`, the estimate `Q(a)` is the mean of the rewards seen. It can be computed incrementally without storing the rewards:

```
Q_{n+1}(a) = Q_n(a) + (1 / N(a)) · (R_n − Q_n(a))
```

This is the template for almost every update in RL: `NewEstimate ← OldEstimate + StepSize · (Target − OldEstimate)`.

**Exploration vs exploitation.**

| Strategy | Rule | Behaviour |
|---|---|---|
| Greedy | always pick `argmax Q(a)` | exploits current knowledge, never explores |
| ε-greedy | with prob. ε pick a random arm, otherwise greedy | keeps sampling every arm forever |

A greedy agent can lock onto a sub-optimal arm after one lucky sample. ε-greedy guarantees every arm is sampled infinitely often, so `Q(a)` converges to `q*(a)`.

## The task

Reproduce the 10-armed testbed:

- Environment: `k = 10` arms. Each run draws fresh true values `q*(a) ~ N(0, 1)`. Pulling arm `a` returns `R ~ N(q*(a), 1)`.
- Agents: greedy (ε = 0), ε = 0.01, ε = 0.1. All start with `Q = 0` and use sample averages.
- Protocol: 1,000 time steps per run, averaged over 200 independent runs (a new bandit per run).
- Metrics: average reward per step, and % of steps on which the optimal arm was chosen.

## Code

| File | Contents |
|---|---|
| [`code/bandit.py`](code/bandit.py) | `KArmedBandit`: the stationary testbed environment |
| [`code/agents.py`](code/agents.py) | `GreedyAgent`, `EpsilonGreedyAgent` |
| [`code/experiment.py`](code/experiment.py) | runs all agents, saves the plots and `results.npz` |

```bash
cd code && python experiment.py     # needs numpy, matplotlib
```

Implementation notes:

- **Random tie-breaking.** Every `Q` starts at 0, so many arms tie early on. Picking the lowest index (`np.argmax`) would bias results. The agents choose uniformly among the tied arms.
- **Separate seeds.** The bandit and the agent each get their own seeded RNG, so runs are reproducible and agents are compared on the same set of bandit problems.
- **Sanity check.** `EpsilonGreedyAgent(ε=0)` is run as well and must behave like `GreedyAgent`.

## Results

Averages over the **last 100 steps** (200 runs):

| Agent | Avg. reward | % optimal action |
|---|---:|---:|
| Greedy (ε = 0) | 1.03 | 34.0 % |
| ε = 0.01 | 1.31 | 57.5 % |
| ε = 0.10 | 1.38 | 80.9 % |

![Average reward](figures/average_reward.png)
![Optimal action %](figures/optimal_action_pct.png)

## Observations

1. **Greedy gets stuck.** It plateaus at about 1.0 reward and picks the best arm only about a third of the time. It commits to whichever arm gave an early good reward and never checks the others.
2. **ε = 0.1 learns fastest.** It finds good arms quickly and reaches roughly 81 % optimal by step 1,000. It would level off near `1 − ε + ε/k = 91 %`, because 10 % of its steps are random by design.
3. **ε = 0.01 is slower but still climbing.** With so little exploration it takes long to discover the best arm. At 1,000 steps it is still rising and would eventually overtake ε = 0.1 in the long run, since it wastes fewer steps on random actions (asymptote about 99 %).
4. **The trade-off is time-dependent.** More exploration pays off early. Less exploration pays off late. This motivates decaying ε, optimistic initial values and UCB (all in the same chapter of the book).
5. **Why average over 200 runs?** A single run is dominated by noise from the particular `q*` drawn. The averaged curves show the behaviour of the *method*, not of one lucky bandit.

## Things to try

- Make the bandit non-stationary (random-walk `q*`) and switch to a constant step size `α`.
- Add optimistic initial values (`Q₀ = 5`) with a greedy agent.
- Implement UCB and a gradient bandit and compare.
