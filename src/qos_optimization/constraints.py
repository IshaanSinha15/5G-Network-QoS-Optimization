import numpy as np


class QoSConstraints:
    """Constraint builder for the three-slice optimization problem."""

    def __init__(self, total_capacity=100.0, minimum_resource=1e-6, minimum_share=None):
        self.capacity = float(total_capacity)
        self.minimum_resource = minimum_resource
        self.minimum_share = None

        if minimum_share is not None:
            self.minimum_share = np.asarray(minimum_share, dtype=float)

    def capacity_constraint(self, allocation):
        return np.sum(allocation) - self.capacity

    def minimum_allocation(self, allocation):
        return allocation - self.minimum_resource

    def minimum_share_constraint(self, allocation):
        allocation = np.asarray(allocation, dtype=float)

        if self.minimum_share is None:
            return allocation - self.minimum_resource

        return allocation - self.minimum_share

    def bounds(self):
        lower_bounds = [self.minimum_resource, self.minimum_resource, self.minimum_resource]

        if self.minimum_share is not None:
            lower_bounds = np.maximum(self.minimum_share, self.minimum_resource)

        return [(float(bound), self.capacity) for bound in lower_bounds]

    def build_constraints(self):
        constraints = [
            {
                "type": "eq",
                "fun": self.capacity_constraint,
            }
        ]

        if self.minimum_share is not None:
            constraints.append(
                {
                    "type": "ineq",
                    "fun": self.minimum_share_constraint,
                }
            )

        return constraints

    def summary(self):
        print()
        print(f"Total Capacity : {self.capacity}")
        print(f"Minimum Allocation : {self.minimum_resource}")
        print("Decision Variables : eMBB, URLLC, mMTC")
        print()