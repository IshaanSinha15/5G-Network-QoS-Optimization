from pathlib import Path
import sys
import os

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from scipy.optimize import minimize

from src.config import EPSILON, SOLVER, TOTAL_CAPACITY

from src.qos_optimization.constraints import QoSConstraints
from src.qos_optimization.objective import QoSObjective


class QoSOptimizer:
    """
    QoS-aware optimizer for SQL Server network slicing data.

    The optimization follows a proportional-fair utility:
        maximize sum_i Priority_i * log(x_i)

    where Priority_i is derived directly from normalized per-slice QoS stress:
    delay, packet loss, and GBR utilization.
    """

    SLICE_ORDER = ["eMBB", "URLLC", "mMTC"]

    def __init__(self):
        self.database = None
        self.objective = QoSObjective()
        self.constraints = QoSConstraints(TOTAL_CAPACITY)
        self.capacity = TOTAL_CAPACITY
        self.df = None
        self.optimized_allocation = None
        self.static_allocation = None
        self.priority_weights = None
        self.minimum_service_factor = float(os.getenv("MIN_SERVICE_FACTOR", "0.3"))

    def load_network_dataset(self):
        print()
        print("=" * 60)
        print("Loading Network Dataset")
        print("=" * 60)

        if self.database is None:
            from src.database import DatabaseManager

            self.database = DatabaseManager()

        self.df = self.database.load_network_dataset()

        print()
        print(f"Rows : {len(self.df)}")
        print(f"Columns : {len(self.df.columns)}")
        print()

        return self.df

    def load_data(self):
        return self.load_network_dataset()

    def _validate_required_columns(self):
        required_columns = {
            "slice_name",
            "packet_delay",
            "packet_loss_rate",
            "gbr",
            "non_gbr",
        }
        missing_columns = required_columns.difference(self.df.columns)
        if missing_columns:
            raise ValueError(
                "Missing required columns: " + ", ".join(sorted(missing_columns))
            )

    def count_slice_demand(self):
        print()
        print("=" * 60)
        print("Counting Slice Demand")
        print("=" * 60)

        slice_demand = (
            self.df.groupby("slice_name")
            .size()
            .astype(float)
            .reindex(self.SLICE_ORDER, fill_value=0.0)
        )

        print()
        print(slice_demand)
        print()

        return slice_demand

    def normalize_demand(self, slice_demand):
        print()
        print("=" * 60)
        print("Normalizing Demand")
        print("=" * 60)

        normalized_demand = slice_demand / slice_demand.sum()
        normalized_demand = normalized_demand.reindex(
            ["eMBB", "URLLC", "mMTC"],
            fill_value=0,
        )
        normalized_demand = normalized_demand.fillna(0)

        print()
        print(normalized_demand)
        print()

        return normalized_demand.values

    def calculate_slice_demand(self):
        slice_demand = self.count_slice_demand()
        return self.normalize_demand(slice_demand)

    def _compute_minimum_share(self, observed_demand):
        demand_series = pd.Series(observed_demand, index=self.SLICE_ORDER, dtype=float)
        demand_series = demand_series.reindex(self.SLICE_ORDER, fill_value=0.0)

        if demand_series.sum() <= 0:
            demand_ratio = pd.Series(
                np.full(len(self.SLICE_ORDER), 1.0 / len(self.SLICE_ORDER)),
                index=self.SLICE_ORDER,
            )
        else:
            demand_ratio = demand_series / demand_series.sum()

        minimum_share = self.minimum_service_factor * demand_ratio * self.capacity
        minimum_share = np.maximum(minimum_share.values.astype(float), EPSILON)

        return minimum_share

    def compute_static_allocation(self):
        demand_weights = self.calculate_slice_demand()
        static_allocation = demand_weights * self.capacity
        static_series = pd.Series(static_allocation, index=self.SLICE_ORDER)
        self.static_allocation = static_series.to_dict()

        print()
        print("=" * 60)
        print("Traditional Static Allocation")
        print("=" * 60)
        print(static_series)
        print()

        return static_series

    @staticmethod
    def _min_max_normalize(values):

        values = values.astype(float)

        lower = values.min()

        upper = values.max()

        if np.isclose(upper, lower):

            return pd.Series(

                np.full(len(values), 0.5),

                index=values.index

            )

        normalized = (

            values - lower

        ) / (

            upper - lower

        )

        return normalized.clip(lower=EPSILON)

    def compute_qos_priority_weights(self):

        print()
        print("=" * 60)
        print("Computing QoS Priority Weights")
        print("=" * 60)

        per_slice = (
            self.df.groupby("slice_name")
            .agg(
                mean_delay=("packet_delay", "mean"),
                mean_packet_loss=("packet_loss_rate", "mean"),
                mean_gbr=("gbr", "mean"),
                mean_non_gbr=("non_gbr", "mean"),

                healthcare=("healthcare", "mean"),
                public_safety=("public_safety", "mean"),
                ar_vr=("ar_vr_gaming", "mean"),
                industry=("industry_4_0", "mean"),
                smart_transport=("smart_transportation", "mean"),
                iot=("iot", "mean"),
            )
            .reindex(self.SLICE_ORDER, fill_value=0)
        )

        per_slice["gbr_utilization"] = (

            per_slice["mean_gbr"]

            /

            (

                per_slice["mean_gbr"]

                +

                per_slice["mean_non_gbr"]

                +

                EPSILON

            )

        )

        delay_norm = self._min_max_normalize(
            per_slice["mean_delay"]
        )

        loss_norm = self._min_max_normalize(
            per_slice["mean_packet_loss"]
        )

        gbr_norm = self._min_max_normalize(
            per_slice["gbr_utilization"]
        )

        service_score = (

            1.50 * per_slice["public_safety"]

            +

            1.40 * per_slice["healthcare"]

            +

            1.20 * per_slice["ar_vr"]

            +

            1.15 * per_slice["smart_transport"]

            +

            1.10 * per_slice["industry"]

            +

            1.00 * per_slice["iot"]

        )
        service_score = service_score.fillna(0)

        service_norm = self._min_max_normalize(
            service_score
        )

        qos_priority = (

            delay_norm

            *

            loss_norm

            *

            gbr_norm

            *

            service_norm

        ) ** 0.25

        priority_sum = qos_priority.sum()

        if priority_sum <= EPSILON:
            qos_priority = pd.Series(
                np.full(len(qos_priority), 1.0 / len(qos_priority)),
                index=qos_priority.index
            )
        else:
            qos_priority = qos_priority / priority_sum

        self.priority_weights = qos_priority.to_dict()

        report = pd.DataFrame({

            "Delay": per_slice["mean_delay"],

            "Loss": per_slice["mean_packet_loss"],

            "GBR": per_slice["gbr_utilization"],

            "Service": service_score,

            "Priority": qos_priority

        })

        print(report)

        print()

        return qos_priority

    def run_optimization(self):
        print()
        print("=" * 60)
        print("Running SLSQP Optimization")
        print("=" * 60)

        self._validate_required_columns()
        static_allocation = self.compute_static_allocation()
        qos_priority = self.compute_qos_priority_weights()

        priority_weights = qos_priority.values.astype(float)

        observed_demand = self.count_slice_demand()
        minimum_share = self._compute_minimum_share(observed_demand)

        if minimum_share.sum() > self.capacity + EPSILON:
            raise ValueError(
                "Infeasible minimum service factor: "
                f"beta={self.minimum_service_factor} produces lower bounds "
                f"that exceed total capacity {self.capacity}."
            )

        residual_capacity = self.capacity - minimum_share.sum()
        priority_total = priority_weights.sum()

        if priority_total <= 0:
            supplemental = np.full(len(self.SLICE_ORDER), residual_capacity / len(self.SLICE_ORDER))
        else:
            supplemental = residual_capacity * (priority_weights / priority_total)

        initial_allocation = minimum_share + supplemental
        self.constraints = QoSConstraints(self.capacity, minimum_share=minimum_share)

        bounds = self.constraints.bounds()

        print()
        print("Minimum Share Bounds (Demand-scaled)")
        print(pd.Series(minimum_share, index=self.SLICE_ORDER))
        print()

        result = minimize(
            fun=lambda allocation: self.objective.objective(
                allocation,
                priority_weights,
            ),
            x0=initial_allocation,
            method=SOLVER,
            bounds=bounds,
            constraints=self.constraints.build_constraints(),
        )

        if not result.success:
            raise RuntimeError("Optimization Failed\n" + result.message)

        allocation = result.x
        allocation = allocation / allocation.sum() * self.capacity

        self.optimized_allocation = {
            "eMBB": allocation[0],
            "URLLC": allocation[1],
            "mMTC": allocation[2],
        }

        print()
        print("Optimization Successful")
        print()
        print(f"eMBB  : {allocation[0]:.2f}%")
        print(f"URLLC : {allocation[1]:.2f}%")
        print(f"mMTC  : {allocation[2]:.2f}%")
        print()

        metrics = self.objective.evaluate(allocation, priority_weights)
        print(f"Network Utility : {metrics['Network Utility']:.4f}")
        print(f"Jain Fairness   : {metrics['Jain Fairness']:.4f}")
        print()

        return self.optimized_allocation

    def optimize(self):
        return self.run_optimization()

    def assign_optimized_resource(self):

        print()
        print("=" * 60)
        print("Assigning Optimized Resources (Dynamic)")
        print("=" * 60)

        optimized_frames = []

        grouped = self.df.groupby(
            ["time", "lte_5g_category"],
            sort=False,
        )

        for (_, _), group in grouped:
            print(group["slice_name"].value_counts())

            allocation = self.optimize_group(group)

            temp = group.copy()

            temp["optimized_resource"] = temp["slice_name"].map(allocation)

            optimized_frames.append(temp)

        self.df = (
            pd.concat(optimized_frames)
            .sort_index()
            .reset_index(drop=True)
        )

        print(self.df[
            [
                "time",
                "sector_name",
                "slice_name",
                "optimized_resource",
            ]
        ].head())

        return self.df

    def apply_allocation(self):
        return self.assign_optimized_resource()

    def estimate_optimized_metrics(self):
        return self.recompute_metrics()

    def recompute_metrics(self):

        print()
        print("=" * 60)
        print("Recomputing Optimized QoS Metrics")
        print("=" * 60)

        self._validate_required_columns()

        optimized_delay = []
        optimized_loss = []
        optimized_sla = []
        optimized_qos = []
        gain_values = []

        grouped = self.df.groupby(
            ["time", "lte_5g_category"],
            sort=False
        )

        for (_, _), group in grouped:

            allocation_map = (
                group.groupby("slice_name")["optimized_resource"]
                .first()
                .to_dict()
            )

            allocation_mean = max(np.mean(list(allocation_map.values())),EPSILON)

            avg_delay = group["packet_delay"].mean()
            avg_loss = group["packet_loss_rate"].mean()

            for _, row in group.iterrows():

                # ---------------------------------------
                # Dynamic resource gain
                # ---------------------------------------

                resource_gain = (
                    allocation_map[row["slice_name"]]
                    /
                    max(allocation_mean, EPSILON)
                )

                # ---------------------------------------
                # Current QoS stress
                # ---------------------------------------

                delay_factor = (
                    row["packet_delay"]
                    /
                    max(avg_delay, EPSILON)
                )

                loss_factor = (
                    row["packet_loss_rate"]
                    /
                    max(avg_loss, EPSILON)
                )

                gbr_utilization = (
                    row["gbr"]
                    /
                    (
                        row["gbr"]
                        +
                        row["non_gbr"]
                        +
                        EPSILON
                    )
                )

                # ---------------------------------------
                # QoS-aware optimization gain
                # ---------------------------------------

                gain = (

                    0.50 * resource_gain +

                    0.25 * delay_factor +

                    0.15 * loss_factor +

                    0.10 * gbr_utilization

                )

                gain = max(gain, 0.50)

                gain_values.append(gain)

                # ---------------------------------------
                # Optimized delay
                # ---------------------------------------

                new_delay = row["packet_delay"] / (1.0 + gain)

                # ---------------------------------------
                # Optimized packet loss
                # ---------------------------------------

                new_loss = row["packet_loss_rate"] / (1.0 + 0.75 * gain)

                new_loss = np.clip(new_loss, 0.0, 1.0)

                # ---------------------------------------
                # SLA
                # ---------------------------------------

                sla = float(
                    (new_delay <= 100)
                    and
                    (new_loss <= 0.01)
                )

                # ---------------------------------------
                # QoS utility
                # ---------------------------------------

                delay_utility = np.exp(-new_delay / 100)

                loss_utility = np.exp(-100 * new_loss)

                qos = (
                    delay_utility *
                    loss_utility *
                    max(sla, EPSILON)
                ) ** (1 / 3)

                optimized_delay.append(new_delay)
                optimized_loss.append(new_loss)
                optimized_sla.append(sla)
                optimized_qos.append(qos)

        self.df["gain"] = gain_values
        self.df["optimized_packet_delay"] = optimized_delay
        self.df["optimized_packet_loss"] = optimized_loss
        self.df["optimized_sla"] = optimized_sla
        self.df["optimized_qos"] = optimized_qos

        print()

        print(
            self.df[
                [
                    "time",
                    "sector_name",
                    "slice_name",
                    "optimized_resource",
                    "optimized_packet_delay",
                    "optimized_packet_loss",
                    "optimized_qos",
                    "optimized_sla",
                ]
            ].head()
        )

        return self.df

    def write_results(self):
        print()
        print("=" * 60)
        print("Writing Optimization Network Dataset")
        print("=" * 60)

        self.database.save_optimized_network_dataset(self.df)

        print()
        print("optimization_network_dataset saved successfully.")
        print()

        from pathlib import Path

        output_path = Path("outputs")
        output_path.mkdir(exist_ok=True)

        self.df.to_csv(
            output_path / "optimization_network_dataset.csv",
            index=False,
        )

    def save_results(self):
        return self.write_results()

    def run(self):

        self.load_network_dataset()

        self.assign_optimized_resource()

        self.recompute_metrics()

        self.write_results()

        print()
        print("=" * 60)
        print("QoS Optimization Complete")
        print("=" * 60)

        return self.df
    
    def optimize_group(self, group_df):

        """
        Runs the existing optimizer on a single
        network state (Time × Sector).

        Returns

        {
            "eMBB": ...,
            "URLLC": ...,
            "mMTC": ...
        }

        """

        original_df = self.df

        original_static = self.static_allocation

        original_priority = self.priority_weights

        original_result = self.optimized_allocation

        try:

            self.df = group_df.copy()

            self.static_allocation = None

            self.priority_weights = None

            self.optimized_allocation = None

            self.run_optimization()

            return self.optimized_allocation.copy()

        finally:

            self.df = original_df

            self.static_allocation = original_static

            self.priority_weights = original_priority

            self.optimized_allocation = original_result

if __name__ == "__main__":
    optimizer = QoSOptimizer()
    optimizer.run()