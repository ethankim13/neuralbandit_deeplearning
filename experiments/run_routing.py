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
from LLM.baseline_router import load_picks
from models.sentence_encoder import load_embeddings
from nonstationary.drift_injector import inject, load_outcomes

try:
    from algorithms.neuralbandit3 import NeuralBandit3
except ImportError:
    NeuralBandit3 = None   # skipped until Ethan adds it


OUTCOMES = "data/outcomes.npz"
PASSES = 3                 # each prompt is seen about three times per run
SEEDS = [0, 1, 2, 3, 4]

# Drift settings, passed to inject() in nonstationary/drift_injector.py
SCENARIOS = {
    "none": {},
    "task_mix": {"before": [1, 1, 0], "after": [0, 0, 1]},  # math + coding, then only Q&A
    "regression": {"target": 1, "source": 2},               # coding model drops to the general model's level
}


def run_one(name, X, stream, picks, seed):
    """Play one stream with one router. Returns the arm chosen at every step."""

    dim, n_arms = X.shape[1], stream.Q.shape[1]

    if name == "nb1":
        router = NeuralBandit1(input_dim=dim, n_arms=n_arms, learning_rate=0.1, seed=seed)
    elif name == "nb2":
        router = NeuralBandit2(input_dim=dim, n_arms=n_arms, seed=seed)
    elif name == "nb3":
        router = NeuralBandit3(input_dim=dim, n_arms=n_arms, seed=seed)
    elif name == "linucb":
        router = LinUCB(n_arms, dim, alpha=0.1, seed=seed)
    elif name == "random":
        router = RandomPolicy(n_arms, seed=seed)

    best_arm = int(stream.Q.mean(axis=0).argmax())   # best single model, in hindsight
    arms = np.empty(len(stream.order), dtype=int)

    for t, i in enumerate(stream.order):
        x = X[i]

        if name in ("nb1", "nb2", "nb3"):
            arm, p = router.select_arm(x)
            router.update(x, arm, int(stream.Q[t, arm]), p)
        elif name in ("linucb", "random"):
            arm = router.act(x)
            router.learn(stream.Q[t, arm])
        elif name == "router":
            arm = picks[i]   # prompted-LLM baseline: replay its saved pick
        elif name == "best single model":
            arm = best_arm

        arms[t] = arm

    return arms


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=list(SCENARIOS), default="none")
    scenario = parser.parse_args().scenario

    torch.set_num_threads(1)

    prompts = pd.read_parquet("data/prompts.parquet")
    ids, domains = prompts["id"].tolist(), prompts["domain"].to_numpy()

    # Contexts: standardized embeddings plus a bias feature
    E, _ = load_embeddings("data/embeddings.npy", ids)
    E = E.astype(np.float64)
    E = (E - E.mean(axis=0)) / (E.std(axis=0) + 1e-8)
    X = np.hstack([E, np.ones((len(E), 1))])

    picks, _ = load_picks("data/router_picks.parquet", ids)

    # Use only the prompts that have outcomes (all 1800, or a subset)
    keep = np.isin(ids, np.load(OUTCOMES)["ids"])
    ids, domains, X, picks = [i for i, k in zip(ids, keep) if k], domains[keep], X[keep], picks[keep]
    Q, C = load_outcomes(OUTCOMES, ids)
    HORIZON = PASSES * len(ids)
    print(f"Prompts: {len(ids)} | steps per run: {HORIZON}")

    names = ["nb1", "nb2", "nb3", "linucb", "router", "random", "best single model"]
    if NeuralBandit3 is None:
        names.remove("nb3")

    rows, rewards, regrets = [], {}, {}

    for seed in SEEDS:
        stream = inject(Q, C, domains, scenario, horizon=HORIZON, seed=seed, **SCENARIOS[scenario])
        steps = np.arange(HORIZON)
        stream_domains = domains[stream.order]

        for name in names + ["oracle"]:
            if name == "oracle":
                arms = stream.Q.argmax(axis=1)
            else:
                arms = run_one(name, X, stream, picks, seed)

            reward = stream.Q[steps, arms]
            regret = stream.Q.max(axis=1) - reward   # same as evaluation/regret.py

            rows.append({
                "router": name,
                "seed": seed,
                "accuracy": reward.mean(),
                "accuracy_before_drift": reward[stream.w == 0].mean(),
                "accuracy_after_drift": reward[stream.w == 1].mean() if (stream.w == 1).any() else np.nan,
                "accuracy_math": reward[stream_domains == "math"].mean(),
                "accuracy_coding": reward[stream_domains == "coding"].mean(),
                "accuracy_qa": reward[stream_domains == "qa"].mean(),
                "final_regret": regret.sum(),
                "cost_per_1M_queries": stream.C[steps, arms].mean() * 1e6,   # dollars
            })
            rewards.setdefault(name, []).append(reward)
            regrets.setdefault(name, []).append(regret)
            print(f"seed {seed} | {name:18s} | accuracy {reward.mean():.3f} | regret {regret.sum():.0f}", flush=True)

    out = Path(f"results/{scenario}")
    out.mkdir(parents=True, exist_ok=True)

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "all_runs.csv", index=False)
    summary = runs.drop(columns="seed").groupby("router", sort=False).mean()
    summary.to_csv(out / "summary.csv")

    # Plot: cumulative regret and rolling accuracy, averaged over seeds
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    window = 200

    for name in names:
        ax1.plot(np.cumsum(np.mean(regrets[name], axis=0)), label=name)
        rolling = np.convolve(np.mean(rewards[name], axis=0), np.ones(window) / window, mode="valid")
        ax2.plot(np.arange(window, HORIZON + 1), rolling, label=name)

    if scenario != "none":
        for ax in (ax1, ax2):
            ax.axvline(HORIZON // 2, color="grey", ls="--", lw=0.8)   # drift starts

    ax1.set_ylabel("Cumulative regret")
    ax2.set_ylabel(f"Accuracy (rolling {window} steps)")
    ax1.set_xlabel("Step")
    ax2.set_xlabel("Step")
    ax2.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Scenario: {scenario} (mean over {len(SEEDS)} seeds)")
    fig.tight_layout()
    fig.savefig(out / "regret.png", dpi=150)

    print("\n" + summary.round(4).to_string())
    print(f"\nSaved summary.csv, all_runs.csv and regret.png to {out}/")


if __name__ == "__main__":
    main()
