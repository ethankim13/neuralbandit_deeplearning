# experiment runner

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from algorithms.neuralbandit1 import NeuralBandit1
from algorithms.neuralbandit2 import NeuralBandit2
from algorithms.neuralbandit_policy import LinUCB, RandomPolicy
from evaluation.regret import instantaneous_regret, cumulative_regret
from LLM.baseline_router import PromptedLMRouter, load_picks
from models.sentence_encoder import load_embeddings
from nonstationary.drift_injector import (
    SCENARIOS, inject, load_outcomes, parse_mix, stream_picks
)

try:
    from algorithms.neuralbandit3 import NeuralBandit3
except ImportError:
    NeuralBandit3 = None


ARM_NAMES = ["math model", "coding model", "general model"]


# One interface for every router: act(x) -> arm, learn(x, reward)

class SelectUpdate:
    """Ethan's NeuralBandits: select_arm(x) -> (arm, p), update(x, arm, r, p)."""

    def __init__(self, bandit):
        self.bandit = bandit

    def act(self, x):
        self.arm, self.p = self.bandit.select_arm(x)
        return self.arm

    def learn(self, x, reward):
        self.bandit.update(x, self.arm, int(reward), self.p)


class ActLearn:
    """Policies from algorithms/neuralbandit_policy.py: act(x), learn(r)."""

    def __init__(self, policy):
        self.policy = policy

    def act(self, x):
        return self.policy.act(x)

    def learn(self, x, reward):
        self.policy.learn(float(reward))


class Router:
    """Prompted-LLM baseline: replays the cached picks."""

    def __init__(self, picks):
        self.router = PromptedLMRouter(picks)

    def act(self, x):
        return self.router.select(x)

    def learn(self, x, reward):
        self.router.update(None, reward)


class Fixed:
    """Always plays one arm."""

    def __init__(self, arm):
        self.arm = arm

    def act(self, x):
        return self.arm

    def learn(self, x, reward):
        pass


def make_router(name, dim, n_arms, seed, args, picks):

    if name == "nb1":
        return SelectUpdate(NeuralBandit1(
            input_dim=dim, n_arms=n_arms, hidden_dim=args.hidden,
            gamma=args.gamma, learning_rate=args.lr, seed=seed))

    if name == "nb2":
        return SelectUpdate(NeuralBandit2(
            input_dim=dim, n_arms=n_arms, gamma=args.gamma,
            gamma_model=args.gamma_model, seed=seed))

    if name == "nb3":
        return SelectUpdate(NeuralBandit3(
            input_dim=dim, n_arms=n_arms, gamma=args.gamma,
            gamma_model=args.gamma_model, seed=seed))

    if name == "linucb":
        return ActLearn(LinUCB(n_arms, dim, alpha=args.alpha, seed=seed))

    if name == "random":
        return ActLearn(RandomPolicy(n_arms, seed=seed))

    if name == "router":
        return Router(picks)

    raise ValueError(f"Unknown router: {name}")


def run_one(router, X, stream, domains):
    """Play one stream. Returns per-step arm, reward, regret, cost."""

    T = len(stream.order)
    arms = np.empty(T, dtype=int)

    for t, i in enumerate(stream.order):
        x = X[i]
        arm = router.act(x)
        router.learn(x, stream.Q[t, arm])
        arms[t] = arm

    steps = np.arange(T)
    reward = stream.Q[steps, arms]
    regret = np.array([
        instantaneous_regret(stream.Q[t].astype(int), arms[t]) for t in steps
    ])
    cost = stream.C[steps, arms]

    return arms, reward, regret, cost


def summarize(name, seed, reward, regret, cost, arms, stream, domains):

    row = {
        "router": name,
        "seed": seed,
        "accuracy": reward.mean(),
        "final_regret": regret.sum(),
        "cost_per_1M_queries": cost.mean() * 1e6,  # dollars
    }

    before, after = stream.w == 0, stream.w == 1
    row["accuracy_before_drift"] = reward[before].mean() if before.any() else np.nan
    row["accuracy_after_drift"] = reward[after].mean() if after.any() else np.nan

    stream_domains = domains[stream.order]

    for d in ["math", "coding", "qa"]:
        row[f"accuracy_{d}"] = reward[stream_domains == d].mean()

    for k, arm_name in enumerate(ARM_NAMES):
        row[f"share_{arm_name.split()[0]}"] = (arms == k).mean()

    return row


def plot(curves, stream, title, path, window=200):

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    for name, (regret, reward) in curves.items():
        axes[0].plot(regret, label=name)
        rolling = np.convolve(reward, np.ones(window) / window, mode="valid")
        axes[1].plot(np.arange(window, len(reward) + 1), rolling, label=name)

    drift_steps = np.flatnonzero(stream.w > 0)

    if len(drift_steps):
        for ax in axes:
            ax.axvline(drift_steps[0], color="grey", ls="--", lw=0.8)

    axes[0].set_ylabel("Cumulative regret (vs. best model per prompt)")
    axes[1].set_ylabel(f"Accuracy (rolling {window} steps)")

    for ax in axes:
        ax.set_xlabel("Step")
        ax.grid(alpha=0.3)

    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():

    p = argparse.ArgumentParser()
    p.add_argument("--outcomes", default="data/outcomes.npz")
    p.add_argument("--prompts", default="data/prompts.parquet")
    p.add_argument("--embeddings", default="data/embeddings.npy")
    p.add_argument("--picks", default="data/router_picks.parquet")
    p.add_argument("--picks-after", default=None,
                   help="router picks with the new prices (price scenario only)")

    # drift (same meaning as in nonstationary/drift_injector.py)
    p.add_argument("--scenario", choices=SCENARIOS, default="none")
    p.add_argument("--horizon", type=int, default=5400,
                   help="steps per run; 5400 = three passes over the prompts")
    p.add_argument("--t0", type=int, default=None)
    p.add_argument("--width", type=int, default=0)
    p.add_argument("--target", type=int, default=None)
    p.add_argument("--source", type=int, default=None)
    p.add_argument("--factor", type=float, default=1.0)
    p.add_argument("--before", default=None)
    p.add_argument("--after", default=None)

    # routers and their settings
    p.add_argument("--routers", default="nb1,nb2,nb3,linucb,router,random")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--gamma", type=float, default=0.005)
    p.add_argument("--gamma-model", type=float, default=0.1)
    p.add_argument("--hidden", type=int, default=25)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--out", default=None, help="default: results/<scenario>")
    args = p.parse_args()

    torch.set_num_threads(1)

    prompts = pd.read_parquet(args.prompts)
    ids, domains = prompts["id"].tolist(), prompts["domain"].to_numpy()

    E, _ = load_embeddings(args.embeddings, ids)
    E = E.astype(np.float64)
    Z = (E - E.mean(axis=0)) / (E.std(axis=0) + 1e-8)
    X = np.hstack([Z, np.ones((len(Z), 1))])

    Q, C = load_outcomes(args.outcomes, ids)
    picks, _ = load_picks(args.picks, ids)
    picks_after = None if args.picks_after is None else load_picks(args.picks_after, ids)[0]

    routers = [r.strip() for r in args.routers.split(",")]

    if "nb3" in routers and NeuralBandit3 is None:
        print("Skipping nb3: algorithms/neuralbandit3.py has no NeuralBandit3 class yet")
        routers.remove("nb3")

    seeds = [int(s) for s in args.seeds.split(",")]
    out = Path(args.out or f"results/{args.scenario}")
    out.mkdir(parents=True, exist_ok=True)

    rows, curves = [], {}

    for seed in seeds:

        stream = inject(
            Q, C, domains, args.scenario, args.t0, args.width, args.horizon,
            args.target, args.source, args.factor,
            parse_mix(args.before), parse_mix(args.after), seed
        )

        stream_router_picks = stream_picks(stream, picks, picks_after)

        players = {
            name: make_router(name, X.shape[1], Q.shape[1], seed, args, stream_router_picks)
            for name in routers
        }

        # best single model in hindsight, for this stream
        players["best single model"] = Fixed(int(stream.Q.mean(axis=0).argmax()))

        for name, router in players.items():
            arms, reward, regret, cost = run_one(router, X, stream, domains)
            rows.append(summarize(name, seed, reward, regret, cost, arms, stream, domains))
            curves.setdefault(name, []).append((cumulative_regret(regret), reward))
            print(f"seed {seed} | {name:18s} | accuracy {reward.mean():.3f} | "
                  f"final regret {regret.sum():.0f}", flush=True)

        oracle = stream.Q.max(axis=1)
        rows.append(summarize("oracle", seed, oracle, np.zeros_like(oracle),
                              stream.C[np.arange(len(oracle)), stream.Q.argmax(axis=1)],
                              stream.Q.argmax(axis=1), stream, domains))

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    mean = summary.drop(columns="seed").groupby("router", sort=False).agg(["mean", "std"])
    mean.columns = [f"{a}_{b}" for a, b in mean.columns]
    mean.to_csv(out / "summary_mean.csv")

    mean_curves = {
        name: (np.mean([c[0] for c in runs], axis=0), np.mean([c[1] for c in runs], axis=0))
        for name, runs in curves.items()
    }
    pd.DataFrame({name: c[0] for name, c in mean_curves.items()}).to_csv(
        out / "curves.csv", index_label="step")

    plot(mean_curves, stream, f"Scenario: {args.scenario} (mean over {len(seeds)} seeds)",
         out / "regret.png")

    cols = ["accuracy", "accuracy_before_drift", "accuracy_after_drift", "final_regret", "cost_per_1M_queries"]
    print("\n" + summary.groupby("router", sort=False)[cols].mean().round(4).to_string())
    print(f"\nSaved summary.csv, summary_mean.csv, curves.csv and regret.png to {out}/")


if __name__ == "__main__":
    main()