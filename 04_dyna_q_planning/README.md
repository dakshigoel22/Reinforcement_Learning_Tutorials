# 04 · Planning and Learning: Dyna-Q and Dyna-Q+

*Sutton & Barto, Chapter 8 (Planning and Learning with Tabular Methods), Sections 8.2 and 8.3. The shortcut maze of Example 8.3.*

## Topics covered

- Model-based vs model-free RL
- Dyna architecture: direct RL + model learning + planning
- Q-learning updates on simulated experience
- Non-stationary environments and the exploration bonus of Dyna-Q+

## Background

**Dyna-Q** integrates learning and planning. After every real step the agent does three things:

1. **Direct RL.** One Q-learning update on the real transition:
   `Q(S,A) ← Q(S,A) + α [R + γ max_a Q(S',a) − Q(S,A)]`
2. **Model learning.** Store `Model(S,A) ← (R, S')`. The maze is deterministic, so remembering the last outcome is enough.
3. **Planning.** Repeat `n` times: pick a previously seen `(S,A)` at random, look up `(R, S')` in the model, and apply the same Q-learning update.

Planning lets each real step be reused many times, which spreads reward information through the Q-table much faster than plain Q-learning.

**The problem with a changing world.** The model is only as good as it is up to date. If the environment changes, Dyna-Q keeps planning with an out-of-date model, and with ε-greedy exploration it may never try the newly useful action.

**Dyna-Q+** adds an exploration bonus *only inside planning*. If `τ` is the number of steps since `(S,A)` was last tried for real, the simulated reward is

```
R + κ √τ        (κ = 0.001)
```

Actions that have not been tried for a long time look increasingly attractive, so the agent is pulled back to re-check them. Dyna-Q+ also initialises the model so that, on first visiting a state, all four actions are added as self-loops with reward 0, as if they had been tried at time 0. Otherwise never-tried actions would never receive a bonus.

## The task

The **shortcut maze**, a 6×9 grid:

```
 .  .  .  .  .  .  .  .  G
 .  .  .  .  .  .  .  .  .
 .  .  .  .  .  .  .  .  .
 .  #  #  #  #  #  #  #  #      <- wall before step 500
 .  .  .  .  .  .  .  .  .
 .  .  .  S  .  .  .  .  .
```

- Start `S = (5,3)`, goal `G = (0,8)`. Reward +1 on reaching G (then reset to S), 0 otherwise.
- Initially the only route is around the **left end** of the wall (long path).
- After **time step 500** the wall's right end opens (cell `(3,8)`), creating a much **shorter path**.
- Compare Dyna-Q and Dyna-Q+ over 3,000 steps and 30 runs, using the **same hyperparameters and seeds**:
  `γ = 0.95, α = 1.0, ε = 0.1, n = 10, κ = 0.001`.

## Code

| File | Contents |
|---|---|
| [`code/maze.py`](code/maze.py) | `ShortcutMaze`: environment that opens the shortcut at step 500 |
| [`code/dyna_q.py`](code/dyna_q.py) | `DynaQAgent` (base class with hooks for the model update and planning reward) |
| [`code/dyna_q_plus.py`](code/dyna_q_plus.py) | `DynaQPlusAgent`: subclass adding model initialisation and the bonus |
| [`code/main.py`](code/main.py) | runs both agents, prints summary, plots cumulative reward |

```bash
cd code && python main.py     # needs numpy, matplotlib
```

Dyna-Q+ is implemented as a thin subclass overriding two methods (`update_model`, `planning_reward`), so the difference between the algorithms is exactly those two functions.

## Results

Mean over 30 runs:

| Step | Dyna-Q cumulative reward | Dyna-Q+ cumulative reward |
|---:|---:|---:|
| 500 | 3.03 | 3.20 |
| 1000 | 22.43 | 28.53 |
| 2000 | 85.57 | 100.50 |
| 3000 | 152.60 | 179.70 |

Reward rate (goals per 100 steps):

| Window | Dyna-Q | Dyna-Q+ |
|---|---:|---:|
| steps 300-500 (before change) | 1.22 | 1.38 |
| steps 500-1000 | 3.88 | 5.07 |
| steps 2500-3000 | 6.73 | 8.03 |

Runs that ever used the shortcut cell `(3,8)`:

| Agent | Runs | Median first use |
|---|---:|---|
| Dyna-Q | 15 / 30 | step 643 |
| Dyna-Q+ | 30 / 30 | step 986 |

![Cumulative reward](figures/cumulative_reward.png)

## Observations

1. **Before the change both are similar.** Planning lets both learn the long path within a few hundred steps. Dyna-Q+ is slightly ahead, since its bonus also drives exploration early on.
2. **Dyna-Q only finds the shortcut half the time.** In 15 of 30 runs it never went through the new opening. Its model says every known action leads along the old route, and ε = 0.1 random moves are rarely enough to stumble onto `(3,8)` and then keep it.
3. **Dyna-Q+ finds it in every run.** Even a small bonus (κ = 0.001) grows with `√τ`, so after hundreds of steps without trying the right end of the wall, the simulated reward for trying it becomes large enough to change the greedy policy.
4. **There is a delay.** The median first shortcut use for Dyna-Q+ was step 986, nearly 500 steps after the change. This is the price of the bonus: it takes time for `τ` to grow. The median for Dyna-Q looks earlier (643) only because it is computed over the half of runs that found it by luck.
5. **Cost of exploration.** In a world that never changes, the bonus wastes steps retrying known-bad actions. Dyna-Q+ trades a little steady-state performance for adaptivity, so `κ` matters.
6. **Key takeaway.** A learned model is a hypothesis. Planning against a stale model is confidently wrong, so some mechanism for re-testing old beliefs is needed in non-stationary worlds.

## Things to try

- Build the opposite case (a path that *closes*) and see how each agent copes.
- Sweep `n` (planning steps) and `κ`.
- Replace uniform sampling of model transitions with prioritised sweeping.
