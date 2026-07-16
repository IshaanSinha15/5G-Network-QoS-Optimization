import os
import joblib
import numpy as np
import pandas as pd

from src.database import DatabaseManager


class AllocationPredictor:

    """
    Predicts optimal slice allocations
    using the trained LightGBM model.

    Input:
        data/ml_test_dataset.csv

    Output:
        results/ai_prediction_dataset.csv
        SQL -> ai_prediction_dataset
    """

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

        print("Model Loaded")

        print("Scaler Loaded")

        print("Encoders Loaded")

        print()

    # -------------------------------------------------
    # Load ML Test Dataset
    # -------------------------------------------------

    def load_dataset(self):

        print()

        print("=" * 60)
        print("Loading ML Test Dataset")
        print("=" * 60)

        df = pd.read_csv(

            "data/ml_test_dataset.csv"

        )

        print()

        print(

            f"Rows : {len(df)}"

        )

        print(

            f"Columns : {len(df.columns)}"

        )

        print()

        return df

    # -------------------------------------------------
    # Encode Categorical Features
    # -------------------------------------------------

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

            df[column] = (

                self.encoders[column]

                .transform(

                    df[column]

                )

            )

            print(

                f"{column} encoded"

            )

        print()

        return df

    # -------------------------------------------------
    # Build Feature Matrix
    # -------------------------------------------------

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

        X = X.astype(

            float

        )

        print()

        print(

            f"Feature Shape : {X.shape}"

        )

        print()

        return X
    
        # -------------------------------------------------
    # Predict Allocations
    # -------------------------------------------------

    def predict(self, X):

        print()

        print("=" * 60)
        print("Running LightGBM Prediction")
        print("=" * 60)

        # Standardize using the training scaler
        X_scaled = self.scaler.transform(X)

        # Predict allocations
        prediction = self.model.predict(X_scaled)

        # Ensure non-negative allocations
        prediction = np.maximum(prediction, 0.0)

        # Normalize so each row sums to 100%
        row_sum = prediction.sum(axis=1, keepdims=True)

        row_sum[row_sum == 0] = 1.0

        prediction = prediction / row_sum

        prediction *= 100.0

        print()

        print(f"Predictions : {prediction.shape}")

        print()

        return prediction

    # -------------------------------------------------
    # Save Predictions
    # -------------------------------------------------

    def save_predictions(self, df, prediction):

        output = df.copy()

        output["predicted_eMBB"] = prediction[:, 0]

        output["predicted_URLLC"] = prediction[:, 1]

        output["predicted_mMTC"] = prediction[:, 2]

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

        print("=" * 60)
        print("Prediction Completed")
        print("=" * 60)

        print()

        print(f"CSV Saved : {csv_path}")

        print("SQL Table : ai_prediction_dataset")

        print()

    # -------------------------------------------------
    # Run Complete Pipeline
    # -------------------------------------------------

    def run(self):

        df = self.load_dataset()

        df = self.encode_features(df)

        X = self.build_features(df)

        prediction = self.predict(X)

        self.save_predictions(

            df,

            prediction

        )


if __name__ == "__main__":

    predictor = AllocationPredictor()

    predictor.run()