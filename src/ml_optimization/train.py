import os
import joblib
import pandas as pd

from lightgbm import LGBMRegressor

from sklearn.multioutput import MultiOutputRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


class LightGBMTrainer:

    def __init__(self):

        self.model = MultiOutputRegressor(

            LGBMRegressor(

                objective="regression",

                n_estimators=300,

                learning_rate=0.05,

                num_leaves=31,

                subsample=0.8,

                colsample_bytree=0.8,

                random_state=42

            )

        )

    # ----------------------------------------
    # Load Processed Dataset
    # ----------------------------------------

    def load_data(self):

        X_train = pd.read_csv(

            "data/processed/X_train.csv"

        )

        X_test = pd.read_csv(

            "data/processed/X_test.csv"

        )

        y_train = pd.read_csv(

            "data/processed/y_train.csv"

        )

        y_test = pd.read_csv(

            "data/processed/y_test.csv"

        )

        return (

            X_train,

            X_test,

            y_train,

            y_test

        )

    # ----------------------------------------
    # Train
    # ----------------------------------------

    def train(

        self,

        X_train,

        y_train

    ):

        print()

        print("=" * 60)

        print("Training LightGBM")

        print("=" * 60)

        self.model.fit(

            X_train,

            y_train

        )

        print()

        print("Training Complete")

        print()

    # ----------------------------------------
    # Evaluate
    # ----------------------------------------

    def evaluate(

        self,

        X_test,

        y_test

    ):

        prediction = self.model.predict(

            X_test

        )

        metrics = {}

        targets = [

            "eMBB",

            "URLLC",

            "mMTC"

        ]

        print()

        print("=" * 60)

        print("Evaluation")

        print("=" * 60)

        for i, target in enumerate(targets):

            mae = mean_absolute_error(

                y_test.iloc[:, i],

                prediction[:, i]

            )

            rmse = (

                mean_squared_error(

                    y_test.iloc[:, i],

                    prediction[:, i]

                )

            ) ** 0.5

            r2 = r2_score(

                y_test.iloc[:, i],

                prediction[:, i]

            )

            metrics[target] = {

                "MAE": mae,

                "RMSE": rmse,

                "R2": r2

            }

            print()

            print(target)

            print(

                f"MAE  : {mae:.4f}"

            )

            print(

                f"RMSE : {rmse:.4f}"

            )

            print(

                f"R²   : {r2:.4f}"

            )

        return metrics

    # ----------------------------------------
    # Save
    # ----------------------------------------

    def save(self):

        os.makedirs(

            "models",

            exist_ok=True

        )

        joblib.dump(

            self.model,

            "models/lightgbm_model.pkl"

        )

    # ----------------------------------------
    # Run
    # ----------------------------------------

    def run(self):

        (

            X_train,

            X_test,

            y_train,

            y_test

        ) = self.load_data()

        self.train(

            X_train,

            y_train

        )

        metrics = self.evaluate(

            X_test,

            y_test

        )

        self.save()

        print()

        print("=" * 60)

        print("Model Saved")

        print("=" * 60)

        print()

        return metrics


if __name__ == "__main__":

    trainer = LightGBMTrainer()

    trainer.run()