# 03 · Off-Policy Monte Carlo Prediction with Importance Sampling

*Sutton & Barto, Chapter 5 (Monte Carlo Methods), Sections 5.5 and 5.6.*

## Topics covered

- Monte Carlo prediction from sampled episodes
- On-policy vs off-policy learning (target policy vs behaviour policy)
- Importance sampling ratio
- Ordinary vs weighted importance sampling: bias and variance

## Background

Monte Carlo methods learn values from complete sampled episodes: the value of a state is the expected return, estimated by averaging observed returns.

**Off-policy learning.** We want `v_π`, the value under a **target policy** π, but the data come from a different **behaviour policy** `b`. Averaging returns directly would give `v_b`, which is the wrong quantity. Importance sampling corrects for this by weighting each episode with how much more (or less) likely it is under π than under `b`:

```
ρ = Π_t  π(A_t | S_t) / b(A_t | S_t)
```

(The environment's transition probabilities appear in both numerator and denominator and cancel, so the model is not needed.) Coverage is required: `b(a|s) > 0` wherever `π(a|s) > 0`.

Two estimators from `N` episodes with returns `G_i` and ratios `ρ_i`:

| Estimator | Formula | Bias | Variance |
|---|---|---|---|
| Ordinary IS | `Σ ρ_i G_i / N` | unbiased | can be very large, even unbounded |
| Weighted IS | `Σ ρ_i G_i / Σ ρ_i` | biased, but consistent | much lower |

## The task

A tiny two-state episodic MDP (γ = 1, always starting in `A`):

| State | Action | Next | Reward |
|---|---|---|---|
| A | Left | B | 0 |
| A | Right | Terminal | 1 |
| B | Left | Terminal | 2 |
| B | Right | Terminal | 0 |

- Target policy π: always **Left**. So `v_π(A) = 0 + 2 = 2`.
- Behaviour policy `b`: Left/Right with probability 0.5 in both states.

Procedure: generate 10,000 episodes with `b`, compute `G` and `ρ` for each, estimate `v_π(A)` with both estimators, then **repeat 20 times** to look at the spread of each estimator.

Only three episodes are possible, which makes the maths easy to check by hand:

| Episode | P under `b` | G | ρ | ρ·G |
|---|---:|---:|---:|---:|
| A-Right | 0.50 | 1 | 0 | 0 |
| A-Left, B-Left | 0.25 | 2 | (1/0.5)(1/0.5) = 4 | 8 |
| A-Left, B-Right | 0.25 | 0 | 0 | 0 |

## Code

| File | Contents |
|---|---|
| [`code/off_policy_mc.py`](code/off_policy_mc.py) | episode generator, `compute_return`, `compute_ratio`, both estimators, repetition and plot |

```bash
cd code && python off_policy_mc.py    # seed 0; needs numpy, matplotlib
```

## Results

20 experiments × 10,000 episodes:

| Estimator | Mean of 20 estimates | Std over the 20 |
|---|---:|---:|
| Ordinary IS | 2.0072 | 0.0339 |
| Weighted IS | 2.0000 | 0.0000 |

Ordinary IS scattered between 1.96 and 2.10, while weighted IS returned exactly 2.0000 every time.

![Estimates per experiment](figures/is_estimates.png)

## Observations

1. **Why importance sampling is needed.** The plain average of returns under `b` is `0.5·1 + 0.25·2 + 0.25·0 = 1`, which is `v_b(A)` and not the desired `v_π(A) = 2`. Reweighting by ρ gives `E_b[ρG] = E_π[G]`.
2. **Ordinary IS is unbiased but noisy.** Each term `ρG` is 8 with probability 0.25, else 0. That has mean 2 and variance `0.25·64 − 4 = 12`, so the 10,000-episode average should have std `√(12/10000) ≈ 0.0346`. The measured 0.0339 matches.
3. **Weighted IS is exact here.** The only episode with ρ ≠ 0 is A-Left/B-Left, whose return is always 2. The weighted average of identical returns is exactly 2. This is a special feature of this deterministic MDP.
4. **Weighted IS bias in general.** It divides by the random quantity `Σρ`. With one episode it just returns that episode's `G` regardless of ρ, which is an estimate of `v_b`. The bias vanishes as `N → ∞`.
5. **Why ρ can explode.** ρ is a product over every step. For a deterministic π and a `b` that is uniform over `k` actions, a trajectory that follows π for `T` steps has `ρ = k^T`. In long episodes a few rare trajectories get huge weights and dominate ordinary IS (its variance can be infinite). Weighted IS keeps each weight bounded by 1 after normalisation, so the estimate always stays within the range of observed returns.
6. **Rule of thumb.** Weighted IS is almost always preferred in practice, since a small, shrinking bias is cheap compared with huge variance.

## Things to try

- Lengthen the episodes (e.g. a chain of 10 states) and watch ordinary IS variance explode.
- Make π stochastic and compare the estimators.
- Implement the incremental form of weighted IS (Section 5.6) and off-policy Monte Carlo control.
