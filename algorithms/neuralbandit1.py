import numpy as np
import torch
import torch.nn as nn

from algorithms.reward_network import RewardNetwork


class NeuralBandit1:

    def __init__(
        self,
        input_dim=384,
        n_arms=3,
        hidden_dim=25,
        gamma=0.005,
        learning_rate=0.01,
        seed=42
    ):

        if not 0 < gamma <= 0.5:
            raise ValueError("Invalid exploration rate")

        self.input_dim = input_dim
        self.n_arms = n_arms
        self.hidden_dim = hidden_dim
        self.gamma = gamma
        self.learning_rate = learning_rate

        self.rng = np.random.default_rng(seed)

        torch.manual_seed(seed)

        # One neural network per arm
        self.networks = nn.ModuleList([
            RewardNetwork(input_dim, hidden_dim)
            for _ in range(n_arms)
        ])

        # One optimizer per network
        self.optimizers = [
            torch.optim.SGD(
                network.parameters(),
                lr=learning_rate
            )
            for network in self.networks
        ]

    def predict(self, context):
        """
        Estimate expected rewards for all arms.
        """

        x = torch.as_tensor(
            context, dtype=torch.float32
        )

        with torch.no_grad():
            predictions = [
                network(x).item()
                for network in self.networks
            ]

        return np.array(predictions)

    def action_probabilities(self, context):
        """
        Calculate exploration/exploitation
        probabilities from Algorithm 1.
        """

        predictions = self.predict(context)

        best_arm = int(np.argmax(predictions))

        probabilities = np.full(
            self.n_arms,
            self.gamma / self.n_arms
        )

        probabilities[best_arm] += 1 - self.gamma

        return probabilities

    def select_arm(self, context):
        """
        Sample an arm from its probability
        distribution.
        """

        probabilities = self.action_probabilities(
            context
        )

        arm = int(
            self.rng.choice(
                self.n_arms,
                p=probabilities
            )
        )

        return arm, float(probabilities[arm])

    def update(self, context, arm, reward, probability):
        """
        Importance-weighted gradient update
        for the selected arm only.
        """

        if not 0 < probability <= 1:
            raise ValueError("Invalid selection probability")

        if reward not in (0, 1):
            raise ValueError("Invalid binary reward")

        x = torch.as_tensor(
            context, dtype=torch.float32
        )

        target = torch.tensor(
            float(reward),
            dtype=torch.float32
        )

        network = self.networks[arm]
        optimizer = self.optimizers[arm]

        prediction = network(x)

        loss = (
            0.5 * (prediction - target).pow(2)
            * min(1.0 / probability, 5.0)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        return loss.item()
