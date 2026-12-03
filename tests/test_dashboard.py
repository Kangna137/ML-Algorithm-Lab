import unittest

import numpy as np
import pandas as pd

from app import train_and_evaluate


class DashboardTrainingTests(unittest.TestCase):
    def test_regression_training_returns_predictions_and_metrics(self):
        X = pd.DataFrame({"feature": np.arange(20, dtype=float)})
        y = 2 * X["feature"] + 1

        result = train_and_evaluate(
            X, y, "Regression", "Linear Regression", test_fraction=0.25
        )

        self.assertEqual(len(result["actual"]), 5)
        self.assertEqual(result["predictions"].shape, (5,))
        self.assertEqual(
            set(result["metrics"]), {"MAE", "MSE", "RMSE", "R²"}
        )

    def test_classification_training_returns_class_metrics_and_matrix(self):
        values = np.concatenate((np.arange(10), 100 + np.arange(10))).astype(float)
        X = pd.DataFrame({"feature": values})
        y = np.where(values < 50, "low", "high")

        result = train_and_evaluate(
            X, y, "Classification", "KNN", test_fraction=0.25, k=1
        )

        self.assertEqual(result["confusion_matrix"].shape, (2, 2))
        self.assertEqual(len(result["class_metrics"]), 2)
        self.assertEqual(result["metrics"]["Accuracy"], 1.0)

    def test_decision_tree_training_accepts_categorical_features(self):
        X = pd.DataFrame({"weather": ["sunny", "rainy"] * 10})
        y = np.where(X["weather"] == "sunny", "dry", "wet")

        result = train_and_evaluate(
            X, y, "Classification", "Decision Tree", test_fraction=0.25
        )

        self.assertEqual(result["metrics"]["Accuracy"], 1.0)

    def test_binary_classifiers_train_through_the_dashboard(self):
        values = np.concatenate((np.arange(20), 100 + np.arange(20))).astype(float)
        X = pd.DataFrame({"feature": values})
        y = np.where(values < 50, "low", "high")

        for algorithm in ("Logistic Regression", "Neural Network"):
            with self.subTest(algorithm=algorithm):
                result = train_and_evaluate(
                    X, y, "Classification", algorithm, test_fraction=0.25
                )
                self.assertEqual(result["predictions"].shape, (10,))
                self.assertTrue(np.isfinite(result["metrics"]["Accuracy"]))

    def test_training_rejects_unsupported_and_invalid_inputs(self):
        X = pd.DataFrame({"feature": [1.0, 2.0, 3.0, 4.0]})
        y = np.array([1.0, 2.0, 3.0, 4.0])

        with self.assertRaisesRegex(ValueError, "task and algorithm"):
            train_and_evaluate(X, y, "Regression", "KNN")
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            train_and_evaluate(X, y, "Regression", "Linear Regression", 1)
        with self.assertRaisesRegex(ValueError, "missing values"):
            train_and_evaluate(
                X.assign(feature=np.nan), y, "Regression", "Linear Regression"
            )


if __name__ == "__main__":
    unittest.main()
