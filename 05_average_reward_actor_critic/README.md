# 05 · Average-Reward Actor-Critic on Pendulum

*Sutton & Barto, Chapter 10 (average-reward formulation, differential TD) and Chapter 13 (policy gradient and actor-critic methods).*

## Topics covered

- Continuing tasks and the **average-reward** objective (no discount γ)
- Differential value function and **differential TD error**
- Softmax (categorical) policy parameterisation
- One-step **actor-critic** with neural-network function approximation
- Discretising a continuous action space
- Semi-gradient updates

## Background

In a continuing task with no natural end, the objective can be the **average reward per step** `r̄` rather than a discounted return. Values are measured relative to that average, so the one-step **differential TD error** is:

```
δ = r − r̄ + V(s') − V(s)
```

The three updates share this one signal:

| Part | Update |
|---|---|
| Critic | `w ← w + α_c · δ · ∇V(s)` |
| Actor | `θ ← θ + α_a · δ · ∇ log π(a|s)` |
| Average reward | `r̄ ← r̄ + β · δ` |

How to read it:

- `δ > 0`: the outcome was better than expected, so make that action more likely.
- `δ < 0`: worse than expected, so make it less likely.
- `V(s)` is the **baseline**: subtracting it reduces variance without biasing the policy gradient.
- Updates are **semi-gradient**: δ and `V(s')` are treated as constants, with no gradient through the target.
- There is **no discount γ**. In the average-reward setting, `r̄` plays the role of discounting by defining what "better than normal" means.

## The task

`Pendulum-v1` (Gymnasium): swing a torque-limited pendulum upright and hold it.

- Observation: `[cos θ, sin θ, θ̇]` (3 values). Action: torque in `[−2, 2]`. Reward is always ≤ 0 (a penalty on angle, speed and torque).
- Episodes are truncated at 200 steps. This is a time limit and not a true terminal state, so the critic **still bootstraps** from the last state.
- **Discretise** the torque into 9 actions `{−2, −1.5, …, 2}`.
- **Actor:** MLP 3→128→128→9 (tanh) giving softmax logits, from which an action is sampled.
- **Critic:** MLP 3→128→128→1.
- Hyperparameters: Adam, `α_a = 1e-4`, `α_c = 1e-3`, `β = 1e-3`, `r̄₀ = 0`, angular velocity scaled by 1/8, raw rewards.
- Train 1,000 episodes on 3 seeds (0, 1, 2). Log episode reward, `r̄` and the fraction of steps with `obs[0] > 0.95` (cos θ near 1, i.e. upright).
- Keep the actor checkpoint with the best 50-episode moving average, and evaluate (argmax actions, 20 episodes) the final actor, the best checkpoint and a uniform-random policy.

## Code

| File | Contents |
|---|---|
| [`code/ac.py`](code/ac.py) | networks, training loop, evaluation, plots; a single file |

```bash
pip install torch gymnasium numpy matplotlib
cd code
python ac.py train 0        # also 1, 2; writes final_<seed>.pt, best_<seed>.pt, log_<seed>.json
python ac.py report         # writes ../figures/*.png and eval_table.md
```

Model checkpoints (`*.pt`) are not committed.

## Results

Evaluation over 20 episodes (return per episode, higher is better; 0 is the best possible):

| Seed | Policy | Mean | Std | Min | Max |
|---|---|---:|---:|---:|---:|
| 0 | Final | -831 | 535 | -1519 | -7 |
| 0 | Best ckpt | -941 | 481 | -1519 | -5 |
| 0 | Random | -1200 | 251 | -1744 | -867 |
| 1 | Final | -784 | 552 | -1514 | -7 |
| 1 | Best ckpt | -1137 | 194 | -1514 | -920 |
| 1 | Random | -1161 | 258 | -1641 | -818 |
| 2 | Final | -732 | 589 | -1519 | -11 |
| 2 | Best ckpt | -730 | 591 | -1519 | -6 |
| 2 | Random | -1207 | 249 | -1703 | -884 |

Training summary (50-episode moving average of episode reward):

| Seed | First 50 episodes | Best | Last 50 episodes |
|---|---:|---:|---:|
| 0 | -1199 | -703 (ep 608) | -825 |
| 1 | -1420 | -632 (ep 948) | -911 |
| 2 | -1315 | -682 (ep 949) | -798 |

![Episode reward](figures/reward.png)
![Average reward estimate](figures/rbar.png)
![Upright fraction](figures/upright.png)

## Observations

1. **All three seeds learn.** Moving-average returns improve from about −1200 to −1400 (random level) to about −800 within 1,000 episodes. Evaluated policies beat random in the mean for every seed (about −730 to −830 against about −1200).
2. **The policy is bimodal.** A mean of about −800 with a std of about 550 and a max near −7 means some episodes swing up and balance almost perfectly, while others fail entirely. The agent has learned *a* swing-up, but not reliably from every starting angle.
3. **`r̄` behaves as expected.** It starts at 0, quickly falls to roughly −5 as it learns the true (negative) average reward under the initial policy, then drifts upward and fluctuates between about −2 and −4 as the policy improves. Because `r̄` and the policy chase each other, the estimate is noisy.
4. **The upright fraction rises** to about 0.3 to 0.37 in the last 50 episodes of each seed, from under 0.1 at the start. A random policy almost never sits upright.
5. **Best checkpoint ≠ best policy.** The best-moving-average checkpoint is chosen from noisy training returns (with sampling), while evaluation uses greedy actions on different start states. Seed 1's "best" checkpoint evaluated poorly (−1137) while its final policy did better (−784). Checkpoint selection on a noisy training signal is unreliable. Evaluate candidates on held-out episodes.
6. **Learning is unstable.** Temporary collapses appear in all reward curves. Actor learning rate is the key: `α_a ≥ 1e-3` destabilised training, so the actor learns more slowly than the critic.
7. **Discretisation trade-off.** 9 torques make the policy a simple softmax, but the controller can only chatter between fixed torque levels near the top. Fewer actions (e.g. 3) would be easier to learn but too coarse to balance. A Gaussian policy over continuous torque avoids this.
8. **Why softmax rather than argmax.** The softmax gives a differentiable, stochastic policy: `∇ log π` exists for the actor update, and sampling provides exploration. Argmax has no gradient and never explores.

## Things to try

- Add an entropy bonus or an n-step / eligibility-trace version of the critic.
- Replace the categorical actor with a Gaussian policy over the continuous torque.
- Pick the best checkpoint using greedy-evaluation episodes instead of training returns.
- Average results over more seeds (3 is enough to see learning but not to rank hyperparameters).
