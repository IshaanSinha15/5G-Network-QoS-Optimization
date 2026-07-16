import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler


class DataPreprocessor:

    def __init__(self):

        self.scaler = StandardScaler()

        self.encoders = {}

    # ------------------------------------------
    # Load Dataset
    # ------------------------------------------

    def load_dataset(self):

        print()

        print("=" * 60)
        print("Loading ML Training Dataset")
        print("=" * 60)

        df = pd.read_csv(

            "data/ml_training_dataset.csv"

        )

        print(df.shape)

        return df

    # ------------------------------------------
    # Encode Categories
    # ------------------------------------------

    def encode(self, df):

        categorical_columns = [

            "sector_name",

            "network_generation",

            "hour_category"

        ]

        for column in categorical_columns:

            encoder = LabelEncoder()

            df[column] = encoder.fit_transform(

                df[column]

            )

            self.encoders[column] = encoder

        return df

    # ------------------------------------------
    # Split Features / Labels
    # ------------------------------------------

    def split_xy(self, df):

        X = df.drop(

            columns=[

                "eMBB",

                "URLLC",

                "mMTC"

            ]

        )

        y = df[

            [

                "eMBB",

                "URLLC",

                "mMTC"

            ]

        ]

        return X, y

    # ------------------------------------------
    # Scale
    # ------------------------------------------

    def scale(self, X):

        X_scaled = self.scaler.fit_transform(

            X

        )

        X_scaled = pd.DataFrame(

            X_scaled,

            columns=X.columns

        )

        return X_scaled

    # ------------------------------------------
    # Train Test Split
    # ------------------------------------------

    def split(self, X, y):

        return train_test_split(

            X,

            y,

            test_size=0.20,

            random_state=42,

            shuffle=True

        )

    # ------------------------------------------
    # Save
    # ------------------------------------------

    def save(

        self,

        X_train,

        X_test,

        y_train,

        y_test

    ):

        os.makedirs(

            "data/processed",

            exist_ok=True

        )

        os.makedirs(

            "models",

            exist_ok=True

        )

        X_train.to_csv(

            "data/processed/X_train.csv",

            index=False

        )

        X_test.to_csv(

            "data/processed/X_test.csv",

            index=False

        )

        y_train.to_csv(

            "data/processed/y_train.csv",

            index=False

        )

        y_test.to_csv(

            "data/processed/y_test.csv",

            index=False

        )

        joblib.dump(

            self.scaler,

            "models/scaler.pkl"

        )

        joblib.dump(

            self.encoders,

            "models/encoder.pkl"

        )

    # ------------------------------------------
    # Run
    # ------------------------------------------

    def run(self):

        df = self.load_dataset()

        df = self.encode(df)

        X, y = self.split_xy(df)

        X = self.scale(X)

        X_train, X_test, y_train, y_test = self.split(

            X,

            y

        )

        self.save(

            X_train,

            X_test,

            y_train,

            y_test

        )

        print()

        print("=" * 60)
        print("Preprocessing Complete")
        print("=" * 60)

        print()

        print(

            "Training Samples :", len(X_train)

        )

        print(

            "Testing Samples  :", len(X_test)

        )

        print()

        print(

            "Saved to data/processed/"

        )


if __name__ == "__main__":

    processor = DataPreprocessor()

    processor.run()