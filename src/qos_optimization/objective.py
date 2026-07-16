import numpy as np


class QoSObjective:
    """Network utility objective for QoS-aware resource allocation."""

    def __init__(self, epsilon=1e-9):
        self.epsilon = epsilon

    def network_utility(self, allocation, demand_weights):
        allocation = np.asarray(allocation, dtype=float)
        demand_weights = np.asarray(demand_weights, dtype=float)

        allocation = np.maximum(
            allocation,
            self.epsilon,
        )

        return np.sum(demand_weights * np.log(allocation))

    def fairness(self, allocation):
        allocation = np.asarray(allocation, dtype=float)

        numerator = np.square(np.sum(allocation))
        denominator = len(allocation) * np.sum(np.square(allocation))

        if denominator <= 0:
            return 0.0

        return numerator / denominator

    def objective(self, allocation, demand_weights):
        return -self.network_utility(allocation, demand_weights)

    def evaluate(self, allocation, demand_weights):
        allocation = np.asarray(allocation, dtype=float)

        return {
            "Network Utility": self.network_utility(allocation, demand_weights),
            "Jain Fairness": self.fairness(allocation),
        }

    def summary(self, allocation, demand_weights):
        metrics = self.evaluate(allocation, demand_weights)

        print()
        print(f"Network Utility : {metrics['Network Utility']:.4f}")
        print(f"Jain Fairness   : {metrics['Jain Fairness']:.4f}")
        print()