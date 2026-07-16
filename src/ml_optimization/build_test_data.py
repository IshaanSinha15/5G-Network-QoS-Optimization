import os
import pandas as pd


class TestDataBuilder:

    """
    Builds the ML inference dataset from the
    original unseen testing dataset.

    This script reproduces the same feature
    engineering used for the training dataset,
    except it DOES NOT run the QoS optimizer.

    Output:
        data/ml_test_dataset.csv
    """

    def __init__(self):

        self.input_file = "data/processed/test_dataset.csv"

        self.output_file = "data/ml_test_dataset.csv"

    # -------------------------------------------------
    # Load Original Test Dataset
    # -------------------------------------------------

    def load_dataset(self):

        print()

        print("=" * 60)
        print("Loading Original Test Dataset")
        print("=" * 60)

        df = pd.read_csv(

            self.input_file

        )

        print()

        print(f"Rows Loaded : {len(df)}")

        print()

        return df

    # -------------------------------------------------
    # Build Sector Name
    # (Matches SQL Logic)
    # -------------------------------------------------

    def build_sector_name(self, df):

        conditions = [

            df["healthcare"] == 1,

            df["ar_vr_gaming"] == 1,

            df["industry_4_0"] == 1,

            (
                (df["iot"] == 1)
                |
                (df["iot_devices"] == 1)
                |
                (df["public_safety"] == 1)
                |
                (df["smart_city_home"] == 1)
                |
                (df["smart_transportation"] == 1)
            ),

            df["smartphone"] == 1

        ]

        values = [

            "Healthcare",

            "AR/VR Gaming",

            "Industry 4.0",

            "IoT",

            "Smartphone"

        ]

        df["sector_name"] = "Unknown"

        for condition, value in zip(conditions, values):

            df.loc[condition, "sector_name"] = value

        return df
    # -------------------------------------------------
    # Build Network Generation
    # (Matches SQL Logic)
    # -------------------------------------------------

    def build_network_generation(self, df):

        df["network_generation"] = df["lte_5g"].apply(

            lambda x: "5G" if x == 1 else "LTE"

        )

        return df

    # -------------------------------------------------
    # Build Hour Category
    # (Matches SQL Logic)
    # -------------------------------------------------

    def build_hour_category(self, df):

        def get_category(hour):

            if 0 <= hour <= 5:

                return "Late Night"

            elif 6 <= hour <= 11:

                return "Morning"

            elif 12 <= hour <= 17:

                return "Afternoon"

            elif 18 <= hour <= 21:

                return "Evening"

            else:

                return "Night"

        df["hour_category"] = (

            df["time"]

            .apply(get_category)

        )

        return df
    
        # -------------------------------------------------
    # Aggregate Network States
    # -------------------------------------------------

    def aggregate_dataset(self, df):

        print()

        print("=" * 60)
        print("Building Test Network States")
        print("=" * 60)

        grouped = df.groupby(

            [

                "time",

                "sector_name"

            ]

        )

        records = []

        total = len(grouped)

        counter = 1

        for (

            time_value,

            sector_value

        ), group in grouped:

            print(

                f"[{counter}/{total}] "

                f"Time={time_value} "

                f"Sector={sector_value}"

            )

            counter += 1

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

                    group["network_generation"]

                    .mode()

                    .iloc[0],

                "hour_category":

                    group["hour_category"]

                    .mode()

                    .iloc[0]

            }

            records.append(

                record

            )

        ml_test = pd.DataFrame(

            records

        )

        # ---------------------------------------------
        # Match Training Feature Order Exactly
        # ---------------------------------------------

        feature_order = [

            "time",

            "sector_name",

            "packet_delay",

            "packet_loss_rate",

            "gbr",

            "non_gbr",

            "iot",

            "lte_5g",

            "ar_vr_gaming",

            "healthcare",

            "industry_4_0",

            "iot_devices",

            "public_safety",

            "smart_city_home",

            "smart_transportation",

            "smartphone",

            "network_generation",

            "hour_category"

        ]

        ml_test = ml_test[

            feature_order

        ]

        print()

        print("=" * 60)
        print("Test Dataset Built")
        print("=" * 60)

        print()

        print(

            f"Network States : {len(ml_test)}"

        )

        print(

            f"Features : {len(ml_test.columns)}"

        )

        print()

        return ml_test

    # -------------------------------------------------
    # Save Dataset
    # -------------------------------------------------

    def save_dataset(self, df):

        os.makedirs(

            "data",

            exist_ok=True

        )

        df.to_csv(

            self.output_file,

            index=False

        )

        print()

        print("=" * 60)
        print("ML Test Dataset Saved")
        print("=" * 60)

        print()

        print(

            f"Output : {self.output_file}"

        )

        print()

    # -------------------------------------------------
    # Run Pipeline
    # -------------------------------------------------

    def run(self):

        df = self.load_dataset()

        df = self.build_sector_name(df)

        df = self.build_network_generation(df)

        df = self.build_hour_category(df)

        ml_test = self.aggregate_dataset(df)

        self.save_dataset(

            ml_test

        )


if __name__ == "__main__":

    builder = TestDataBuilder()

    builder.run()