# 02 · Dynamic Programming: Policy Evaluation and Value Iteration

*Sutton & Barto, Chapter 4 (Dynamic Programming), the 4×4 gridworld of Example 4.1.*

## Topics covered

- Markov Decision Processes (states, actions, dynamics `p(s',r|s,a)`, rewards)
- Bellman expectation equation and iterative policy evaluation
- Bellman optimality equation and value iteration
- Extracting a greedy / optimal policy from a value function
- Effect of the discount factor γ

## Background

When the full model of the MDP is known, values can be computed by *planning*, with no interaction needed.

**Bellman expectation equation** (value of a fixed policy π):

```
v_π(s) = Σ_a π(a|s) Σ_{s',r} p(s',r|s,a) [ r + γ v_π(s') ]
```

**Iterative policy evaluation** turns this equation into an update. Start from `V = 0` and sweep over all states, replacing `V(s)` with the right-hand side, until the largest change in a sweep is below a threshold θ.

**Bellman optimality equation** replaces the average over actions with a max:

```
v*(s) = max_a Σ_{s',r} p(s',r|s,a) [ r + γ v*(s') ]
```

**Value iteration** applies this as an update rule. Once converged, the optimal policy is greedy with respect to `v*`:

```
π*(s) = argmax_a Σ_{s',r} p(s',r|s,a) [ r + γ v*(s') ]
```

## The task

The environment is a 4×4 grid, states numbered row by row:

```
  T |  1 |  2 |  3
  4 |  5 |  6 |  7
  8 |  9 | 10 | 11
 12 | 13 | 14 |  T
```

- States 0 and 15 are terminal (value fixed at 0).
- Actions: Up, Down, Left, Right, all deterministic. Moving off the grid leaves the agent in place.
- Reward −1 on every step, so the value of a state is minus the expected number of steps to termination.
- γ = 1, θ = 1e-4.

Steps:

1. Evaluate the **uniform random policy** with iterative policy evaluation.
2. Run **value iteration** to get `v*` and the optimal policy.
3. Check how γ changes the results (γ ∈ {1.0, 0.9, 0.5}).

## Code

| File | Contents |
|---|---|
| [`code/gridworld.py`](code/gridworld.py) | the MDP only: states, `step()`, `transitions()` returning `p(s',r\|s,a)` |
| [`code/policy_evaluation.py`](code/policy_evaluation.py) | `policy_evaluation()` (synchronous sweeps) |
| [`code/value_iteration.py`](code/value_iteration.py) | `value_iteration()`, `greedy_policy()`, arrow rendering |
| [`code/main.py`](code/main.py) | runs everything, prints tables, saves figures |

```bash
cd code && python main.py     # needs numpy, matplotlib; writes ../figures/ by default
```

Design notes:

- **Environment and solution are separate.** The DP code only uses `env.transitions(s, a)`. The same code would work for a stochastic MDP.
- **Synchronous updates.** Each sweep reads from a frozen copy of the previous sweep. This makes one sweep exactly one application of the Bellman operator. The in-place variant from the book converges in fewer sweeps.
- **Ties are kept.** The greedy policy keeps *all* actions that tie for the max, so the optimal policy is shown as a set of arrows per cell.

## Results

**Random policy, `v_π` (γ = 1): converged in 173 sweeps**

```
   0   -14   -20   -22
 -14   -18   -20   -20
 -20   -20   -18   -14
 -22   -20   -14     0
```

**Optimal values `v*`: converged in 4 sweeps**

```
  0   -1   -2   -3
 -1   -2   -3   -2
 -2   -3   -2   -1
 -3   -2   -1    0
```

**Optimal policy** (several arrows means several actions tie):

```
  T    ←    ←   ↓←
  ↑   ↑←  ↑↓←→   ↓
  ↑  ↑↓←→   ↓→   ↓
 ↑→    →    →    T
```

**Discount factor** (sweeps to converge):

| γ | Policy evaluation | Value iteration | Optimal policy changed? |
|---|---:|---:|---|
| 1.0 | 173 | 4 | no |
| 0.9 | 60 | 4 | no |
| 0.5 | 14 | 4 | no |

![Value function of the random policy](figures/policy_evaluation_values.png)
![Optimal value function](figures/optimal_values.png)
![Optimal policy](figures/optimal_policy.png)
![Convergence](figures/convergence.png)
![Effect of gamma](figures/discount_factor.png)

## Observations

1. **Random is expensive.** A random walker needs about 14 to 22 expected steps to terminate, while the optimal agent needs at most 3. `v*(s)` is exactly minus the Manhattan distance to the nearest terminal corner.
2. **Value iteration is far faster here.** The max-backup propagates the true shortest-path distance outward one cell per sweep, so 4 sweeps suffice. Policy evaluation of the random policy needs 173 because information diffuses slowly through random moves.
3. **Greedy w.r.t. `v_π` is already optimal.** Acting greedily on the random policy's values gives an optimal policy after a single improvement step. This is why policy iteration (evaluate → improve → repeat) converges in so few rounds on this task.
4. **γ affects values and speed, not the policy.** Smaller γ shrinks all values toward 0 and converges faster (the Bellman operator contracts by γ). In this task the optimal policy is unchanged for every γ tested, because the best path is always the shortest path.
5. **Cost.** Each sweep touches every state and action, so DP scales poorly with state-space size. This motivates sampling-based methods (the next chapters).

## Things to try

- Implement in-place (Gauss-Seidel) updates and compare the sweep counts.
- Implement policy iteration and count how many improvement rounds it needs.
- Make the dynamics stochastic (e.g. a 10 % chance of a random move) and see how the policy changes.
