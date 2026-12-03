
from pathlib import Path

import pandas as pd
import torch

from algorithms.neuralbandit2 import NeuralBandit2
from experiments.environment import SyntheticEnvironment
from experiments.runner import run_bandit


def main():

    torch.set_num_threads(1)

    seed = 42
    n_rounds = 10000

    configurations = [
        (hidden_dim, learning_rate)
        for hidden_dim in [1, 5, 25, 50, 100]
        for learning_rate in [0.01, 0.1, 1.0]
    ]

    scenarios = {
        "stationary": None,
        "nonstationary": 2000
    }

    all_results = []

    for scenario, drift_interval in scenarios.items():

        print(f"\nRunning scenario: {scenario}")

        environment = SyntheticEnvironment(
            n_arms=3,
            drift_interval=drift_interval,
            seed=seed
        )

        bandit = NeuralBandit2(
            input_dim=3,
            n_arms=3,
            gamma=0.1,
            gamma_model=0.1,
            configurations=configurations,
            seed=seed
        )

        results = run_bandit(
            bandit=bandit,
            environment=environment,
            n_rounds=n_rounds,
            algorithm_name="NB2",
            log_interval=1000
        )

        results["scenario"] = scenario
        results["seed"] = seed

        all_results.append(results)

    combined = pd.concat(
        all_results,
        ignore_index=True
    )

    output_dir = Path("results/synthetic")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "nb2_results.csv"

    combined.to_csv(output_path, index=False)

    print(f"\nResults saved to {output_path}")

    print("\nAccuracy by scenario:")
    print(
        combined.groupby("scenario")["reward"].mean()
    )


if __name__ == "__main__":
    main()
