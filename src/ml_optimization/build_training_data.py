import os
import pandas as pd

from src.database import DatabaseManager
from src.config import *
from src.qos_optimization.optimizer import QoSOptimizer


class TrainingDataBuilder:

    def __init__(self):

        self.database = DatabaseManager()

        self.optimizer = QoSOptimizer()

    # ------------------------------------
    # Load Training Dataset
    # ------------------------------------

    def load_dataset(self):

        print()

        print("=" * 60)
        print("Loading Training Dataset")
        print("=" * 60)

        return self.database.load_training_dataset()

    # ------------------------------------
    # Build ML Dataset
    # ------------------------------------

    def build(self):

        df = self.load_dataset()

        records = []

        grouped = df.groupby(

            [

                "time",

                "sector_name"

            ]

        )

        total_groups = len(grouped)

        print()

        print(f"Network States : {total_groups}")

        print()

        counter = 1

        for (time_value, sector_value), group in grouped:

            print(

                f"[{counter}/{total_groups}] "

                f"Optimizing "

                f"Time={time_value} "

                f"Sector={sector_value}"

            )

            counter += 1

            # ------------------------------------
            # Run Existing Optimizer
            # ------------------------------------

            allocation = self.optimizer.optimize_group(

                group.copy()

            )

            # ------------------------------------
            # Aggregate Features
            # ------------------------------------

            record = {

                "time":

                    time_value,

                "sector_name":

                    sector_value,

                "packet_delay":

                    group["packet_delay"].mean(),

                "packet_loss_rate":

                    group["packet_loss_rate"].mean(),

                "gbr":

                    group["gbr"].mean(),

                "non_gbr":

                    group["non_gbr"].mean(),

                "iot":

                    group["iot"].mean(),

                "lte_5g":

                    group["lte_5g"].mean(),

                "ar_vr_gaming":

                    group["ar_vr_gaming"].mean(),

                "healthcare":

                    group["healthcare"].mean(),

                "industry_4_0":

                    group["industry_4_0"].mean(),

                "iot_devices":

                    group["iot_devices"].mean(),

                "public_safety":

                    group["public_safety"].mean(),

                "smart_city_home":

                    group["smart_city_home"].mean(),

                "smart_transportation":

                    group["smart_transportation"].mean(),

                "smartphone":

                    group["smartphone"].mean(),

                "network_generation":

                    group["network_generation"].mode().iloc[0],

                "hour_category":

                    group["hour_category"].mode().iloc[0],

                "eMBB":

                    allocation["eMBB"],

                "URLLC":

                    allocation["URLLC"],

                "mMTC":

                    allocation["mMTC"]

            }

            records.append(

                record

            )

        ml_dataset = pd.DataFrame(

            records

        )

        os.makedirs(

            "data",

            exist_ok=True

        )

        output_path = "data/ml_training_dataset.csv"

        ml_dataset.to_csv(

            output_path,

            index=False

        )

        print()

        print("=" * 60)
        print("Training Dataset Created")
        print("=" * 60)

        print()

        print(

            f"Rows : {len(ml_dataset)}"

        )

        print(

            f"Columns : {len(ml_dataset.columns)}"

        )

        print()

        print(

            f"Saved : {output_path}"

        )

        return ml_dataset


if __name__ == "__main__":

    builder = TrainingDataBuilder()

    builder.build()