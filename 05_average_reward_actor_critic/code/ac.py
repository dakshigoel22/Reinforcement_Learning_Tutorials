"""Average-reward softmax actor-critic on Pendulum-v1. Usage: ac.py train SEED | ac.py report"""
import sys, json, numpy as np, torch, torch.nn as nn, gymnasium as gym
from torch.distributions import Categorical

# ---- 1. Config: 9 discrete torques, hyperparameters ----
TORQUES = np.linspace(-2, 2, 9).astype(np.float32)  # 9 discrete actions
EPISODES, ALPHA_A, ALPHA_C, BETA, HID = 1000, 1e-4, 1e-3, 1e-3, 128
SCALE = np.array([1, 1, 1 / 8], dtype=np.float32)  # put angular velocity in [-1, 1]

# ---- 2. Actor / critic networks (3 -> 128 -> 128 -> out, tanh) ----
def net(out):
    return nn.Sequential(nn.Linear(3, HID), nn.Tanh(), nn.Linear(HID, HID), nn.Tanh(), nn.Linear(HID, out))

def prep(o):
    return torch.as_tensor(o * SCALE, dtype=torch.float32)

# ---- 3. Environment setup and checks (obs dim 3, torque [-2, 2], 200 steps) ----
def make_env():
    env = gym.make("Pendulum-v1")
    assert env.observation_space.shape == (3,) and env.action_space.low[0] == -2 and env.action_space.high[0] == 2
    assert env.spec.max_episode_steps == 200
    return env

# ---- 4. Training: one-step differential TD actor-critic ----
def train(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    env = make_env()
    actor, critic = net(9), net(1)
    oa = torch.optim.Adam(actor.parameters(), lr=ALPHA_A)
    oc = torch.optim.Adam(critic.parameters(), lr=ALPHA_C)
    rbar, best_ma, best_state = 0.0, -np.inf, None
    log = dict(reward=[], rbar=[], upright=[])
    for ep in range(EPISODES):
        obs, _ = env.reset(seed=seed * 100000 + ep)
        done, total, up, n = False, 0.0, 0, 0
        while not done:
            # sample action from softmax policy
            s = prep(obs)
            dist = Categorical(logits=actor(s))
            a = dist.sample()
            obs2, r, term, trunc, _ = env.step(np.array([TORQUES[a.item()]]))
            done = term or trunc
            # differential TD error (semi-gradient: delta is constant)
            v = critic(s).squeeze()
            with torch.no_grad():  # bootstrap even at truncation (no terminal state)
                delta = r - rbar + critic(prep(obs2)).squeeze() - v
            # critic, actor and average-reward updates
            oc.zero_grad(); (-delta * v).backward(); oc.step()  # w += ac*delta*grad V
            oa.zero_grad(); (-delta * dist.log_prob(a)).backward(); oa.step()
            rbar += BETA * delta.item()
            total += r; up += obs2[0] > 0.95; n += 1; obs = obs2
        # per-episode logging
        log["reward"].append(total); log["rbar"].append(rbar); log["upright"].append(up / n)
        # keep the actor with the best 50-episode moving average
        if ep >= 49 and (ma := np.mean(log["reward"][-50:])) > best_ma:
            best_ma, best_ep = ma, ep
            best_state = {k: x.clone() for k, x in actor.state_dict().items()}
        if ep % 50 == 0: print(seed, ep, round(total), round(rbar, 2), flush=True)
    torch.save(actor.state_dict(), f"final_{seed}.pt"); torch.save(best_state, f"best_{seed}.pt")
    json.dump({**log, "best_ma": best_ma, "best_ep": best_ep}, open(f"log_{seed}.json", "w"))

# ---- 5. Evaluation: argmax policy (or uniform random if actor is None), 20 episodes ----
def evaluate(actor, seed, n=20):
    env, out = make_env(), []
    for i in range(n):
        obs, _ = env.reset(seed=10**6 + i); done, tot = False, 0.0
        while not done:
            if actor is None: a = RNG.integers(9)
            else:
                with torch.no_grad(): a = actor(prep(obs)).argmax().item()
            obs, r, term, trunc, _ = env.step(np.array([TORQUES[a]])); done = term or trunc; tot += r
        out.append(tot)
    return out

# ---- 6. Report: plots + eval table for all seeds ----
def report(seeds=(0, 1, 2)):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    global RNG
    L = {s: json.load(open(f"log_{s}.json")) for s in seeds}
    ma = lambda x: np.convolve(x, np.ones(50) / 50, "valid")
    for name, key, yl in [("reward", "reward", "Episode reward"), ("rbar", "rbar", "Average-reward estimate"),
                          ("upright", "upright", "Fraction of steps with obs[0] > 0.95")]:
        fig, ax = plt.subplots(1, 2 if key == "reward" else 1, figsize=(12 if key == "reward" else 6, 4))
        ax = np.atleast_1d(ax)
        for s in seeds:
            c = f"C{s}"
            if key == "reward":
                ax[0].plot(L[s][key], c=c, alpha=.5, lw=.6, label=f"seed {s}"); ax[1].plot(range(49, EPISODES), ma(L[s][key]), c=c, label=f"seed {s}")
            else: ax[0].plot(L[s][key], c=c, lw=.8, label=f"seed {s}")
        ax[0].set_title(yl + (" (raw)" if key == "reward" else "")); 
        if key == "reward": ax[1].set_title("50-episode moving average")
        for a_ in ax: a_.set_xlabel("Episode"); a_.legend()
        plt.tight_layout(); plt.savefig(f"../figures/{name}.png", dpi=130); plt.close()
    rows = ["| Seed | Policy | Mean | Std | Min | Max |", "|---|---|---|---|---|---|"]
    for s in seeds:
        for name, actor in [("Final", net(9)), ("Best ckpt", net(9)), ("Random", None)]:
            if actor is not None: actor.load_state_dict(torch.load(f"{name.split()[0].lower()}_{s}.pt"))
            RNG = np.random.default_rng(s)
            e = evaluate(actor, s)
            rows.append(f"| {s} | {name} | {np.mean(e):.0f} | {np.std(e):.0f} | {np.min(e):.0f} | {np.max(e):.0f} |")
        rows.append(f"| {s} | (train: first-50 MA {np.mean(L[s]['reward'][:50]):.0f}, best MA {L[s]['best_ma']:.0f} @ep {L[s]['best_ep']}, last-50 MA {np.mean(L[s]['reward'][-50:]):.0f}) | | | | |")
    open("../figures/eval_table.md", "w").write("\n".join(rows)); print("\n".join(rows))

# ---- 7. Entry point ----
if __name__ == "__main__":
    train(int(sys.argv[2])) if sys.argv[1] == "train" else report()
