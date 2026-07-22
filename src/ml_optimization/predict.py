import os
import joblib
import numpy as np
import pandas as pd

from src.database import DatabaseManager
from src.config import EPSILON


class AllocationPredictor:
    """
    Predicts optimal network slice allocations using the
    trained LightGBM model and computes AI QoS metrics
    using the same mathematical model as the optimizer.

    Input:
        data/ml_test_dataset.csv

    Output:
        results/ai_prediction_dataset.csv
        SQL -> ai_prediction_dataset
    """

    SLICE_ORDER = ["eMBB", "URLLC", "mMTC"]

    def __init__(self):

        self.database = DatabaseManager()

        print()
        print("=" * 60)
        print("Loading Trained Objects")
        print("=" * 60)

        self.model = joblib.load(
            "models/lightgbm_model.pkl"
        )

        self.scaler = joblib.load(
            "models/scaler.pkl"
        )

        self.encoders = joblib.load(
            "models/encoder.pkl"
        )

        print("✓ LightGBM Model Loaded")
        print("✓ Feature Scaler Loaded")
        print("✓ Label Encoders Loaded")
        print()

    # --------------------------------------------------
    # Load Dataset
    # --------------------------------------------------

    def load_dataset(self):

        print()
        print("=" * 60)
        print("Loading ML Test Dataset")
        print("=" * 60)

        df = pd.read_csv(
            "data/ml_test_dataset.csv"
        )

        print()
        print(f"Rows    : {len(df)}")
        print(f"Columns : {len(df.columns)}")
        print()

        return df

    # --------------------------------------------------
    # Encode categorical features
    # --------------------------------------------------

    def encode_features(self, df):

        categorical_columns = [
            "sector_name",
            "network_generation",
            "hour_category"
        ]

        print()
        print("=" * 60)
        print("Encoding Features")
        print("=" * 60)

        for column in categorical_columns:

            if column in df.columns:

                df[column] = self.encoders[column].transform(
                    df[column]
                )

                print(f"{column} encoded")

        print()

        return df

    # --------------------------------------------------
    # Build feature matrix
    # --------------------------------------------------

    def build_features(self, df):

        print()
        print("=" * 60)
        print("Building Feature Matrix")
        print("=" * 60)

        training_columns = (
            pd.read_csv(
                "data/processed/X_train.csv",
                nrows=0
            )
            .columns
            .tolist()
        )

        X = df.reindex(
            columns=training_columns
        )

        X = X.astype(float)

        print()
        print(f"Feature Shape : {X.shape}")
        print()

        return X

    # --------------------------------------------------
    # Predict Resource Allocation
    # --------------------------------------------------

    def predict(self, X):

        print()
        print("=" * 60)
        print("Running LightGBM Prediction")
        print("=" * 60)

        X_scaled = self.scaler.transform(X)

        prediction = self.model.predict(X_scaled)

        prediction = np.maximum(
            prediction,
            0.0
        )

        row_sum = prediction.sum(
            axis=1,
            keepdims=True
        )

        row_sum[row_sum == 0] = 1.0

        prediction = (
            prediction / row_sum
        ) * 100.0

        print()
        print(f"Prediction Shape : {prediction.shape}")
        print()

        return prediction
    
        # --------------------------------------------------
    # Compute AI QoS Metrics
    # --------------------------------------------------

    def compute_ai_metrics(self, df, prediction):

        print("\n" + "=" * 60)
        print("Computing AI QoS Metrics")
        print("=" * 60)

        output = df.copy()

        output["predicted_eMBB"] = prediction[:,0]
        output["predicted_URLLC"] = prediction[:,1]
        output["predicted_mMTC"] = prediction[:,2]

        output["allocation_factor"]=np.sqrt((output["predicted_eMBB"]/100)*(output["predicted_URLLC"]/100)*(output["predicted_mMTC"]/100))

        ai_gain=[]
        ai_delay=[]
        ai_loss=[]
        ai_qos=[]
        ai_sla=[]

        grouped=output.groupby(["time","sector_name"],sort=False)

        for _,group in grouped:

            avg_delay=max(group["packet_delay"].mean(),EPSILON)
            avg_loss=max(group["packet_loss_rate"].mean(),EPSILON)
            avg_alloc=max(group["allocation_factor"].mean(),EPSILON)

            for _,row in group.iterrows():

                resource_gain=row["allocation_factor"]/avg_alloc
                delay_factor=row["packet_delay"]/avg_delay
                loss_factor=row["packet_loss_rate"]/avg_loss
                gbr_utilization=row["gbr"]/(row["gbr"]+row["non_gbr"]+EPSILON)

                gain=0.50*resource_gain+0.25*delay_factor+0.15*loss_factor+0.10*gbr_utilization
                gain=max(gain,0.5)

                new_delay=row["packet_delay"]/(1+gain)
                new_loss=row["packet_loss_rate"]/(1+0.75*gain)
                new_loss=np.clip(new_loss,0,1)

                sla=float(new_delay<=100 and new_loss<=0.01)

                delay_utility=np.exp(-new_delay/100)
                loss_utility=np.exp(-100*new_loss)

                qos=(delay_utility*loss_utility*max(sla,EPSILON))**(1/3)

                ai_gain.append(gain)
                ai_delay.append(new_delay)
                ai_loss.append(new_loss)
                ai_qos.append(qos)
                ai_sla.append(sla)

        output["ai_gain"]=ai_gain
        output["ai_packet_delay"]=ai_delay
        output["ai_packet_loss"]=ai_loss
        output["ai_qos"]=ai_qos
        output["ai_sla"]=ai_sla

        print("\nAI QoS Metrics Computed Successfully\n")

        return output
        # --------------------------------------------------
    # Save AI Prediction Dataset
    # --------------------------------------------------

    def save_predictions(self, output):

        print()
        print("=" * 60)
        print("Saving AI Prediction Dataset")
        print("=" * 60)

        os.makedirs(
            "results",
            exist_ok=True
        )

        csv_path = "results/ai_prediction_dataset.csv"

        output.to_csv(
            csv_path,
            index=False
        )

        output.to_sql(
            "ai_prediction_dataset",
            self.database.engine,
            if_exists="replace",
            index=False
        )

        print()
        print("Prediction Dataset Saved Successfully")
        print()

        print(f"CSV : {csv_path}")
        print("SQL : ai_prediction_dataset")

        print()

        print("=" * 60)
        print("AI Evaluation Summary")
        print("=" * 60)

        print()

        print(
            f"Average eMBB Allocation : "
            f"{output['predicted_eMBB'].mean():.2f}%"
        )

        print(
            f"Average URLLC Allocation : "
            f"{output['predicted_URLLC'].mean():.2f}%"
        )

        print(
            f"Average mMTC Allocation : "
            f"{output['predicted_mMTC'].mean():.2f}%"
        )

        print()

        print(
            f"Average Packet Delay : "
            f"{output['ai_packet_delay'].mean():.2f}"
        )

        print(
            f"Average Packet Loss : "
            f"{output['ai_packet_loss'].mean():.6f}"
        )

        print(
            f"Average QoS : "
            f"{output['ai_qos'].mean():.4f}"
        )

        print(
            f"SLA Success : "
            f"{100*output['ai_sla'].mean():.2f}%"
        )

        print()

    # --------------------------------------------------
    # Run Complete Pipeline
    # --------------------------------------------------

    def run(self):

        df = self.load_dataset()

        encoded_df = self.encode_features(
            df.copy()
        )

        X = self.build_features(
            encoded_df
        )

        prediction = self.predict(
            X
        )

        output = self.compute_ai_metrics(
            df,
            prediction
        )

        self.save_predictions(
            output
        )

        print()
        print("=" * 60)
        print("AI Prediction Complete")
        print("=" * 60)

        return output


if __name__ == "__main__":

    predictor = AllocationPredictor()

    predictor.run()



