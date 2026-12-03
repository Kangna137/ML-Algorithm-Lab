import unittest

import numpy as np
import pandas as pd

from algorithms.decision_tree import DecisionTree, information_gain
from algorithms.knn import KNN
from algorithms.linear_regression import LinearRegression
from algorithms.logistic_regression import LogisticRegression
from algorithms.neural_networks import NeuralNetwork
from evaluation.classification_metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from evaluation.regression_metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    rmse,
)


class AlgorithmTests(unittest.TestCase):
    def test_linear_regression_fits_scaled_features(self):
        X = np.arange(1, 11)
        y = 3 * X + 2
        model = LinearRegression(learning_rate=0.1, epochs=1000).fit(X, y)
        np.testing.assert_allclose(model.predict([4, 8]), [14, 26], atol=0.1)

    def test_logistic_regression_handles_two_dimensional_features(self):
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 1], [1, 2]])
        y = np.array(["low", "low", "low", "high", "high", "high"])
        model = LogisticRegression(epochs=1500).fit(X, y)
        self.assertEqual(model.predict(X).shape, y.shape)
        self.assertTrue(np.all(np.isfinite(model.predict_proba(X))))

    def test_knn_predicts_and_rejects_invalid_k(self):
        X = np.array([[0, 0], [1, 1], [10, 10], [11, 11]])
        y = np.array([0, 0, 1, 1])
        model = KNN(k=1).fit(X, y)
        np.testing.assert_array_equal(model.predict([[0.5, 0.5], [10.5, 10.5]]), [0, 1])
        with self.assertRaises(ValueError):
            KNN(k=5).fit(X, y)

    def test_decision_tree_information_gain_and_unseen_values(self):
        X = pd.DataFrame({"weather": ["sun", "sun", "rain", "rain"]})
        y = np.array(["no", "no", "yes", "yes"])
        self.assertAlmostEqual(information_gain(X, y, "weather"), 1.0)
        model = DecisionTree().fit(X, y)
        self.assertEqual(model.predict(pd.DataFrame({"weather": ["sun"]}))[0], "no")
        self.assertEqual(model.predict(pd.DataFrame({"weather": ["snow"]}))[0], "no")

    def test_decision_tree_splits_numeric_features_by_threshold(self):
        X = np.array([[1], [2], [3], [4]])
        y = np.array(["low", "low", "high", "high"])
        self.assertAlmostEqual(information_gain(X, y, 0), 1.0)
        model = DecisionTree().fit(X, y)
        np.testing.assert_array_equal(
            model.predict([[1.5], [3.5]]), ["low", "high"]
        )

    def test_decision_tree_reuses_numeric_feature_in_child_nodes(self):
        X = np.arange(1, 7).reshape(-1, 1)
        y = np.array(["low", "low", "middle", "middle", "high", "high"])
        model = DecisionTree().fit(X, y)
        np.testing.assert_array_equal(
            model.predict([[1], [3], [5]]), ["low", "middle", "high"]
        )

    def test_neural_network_forward_and_backprop_shapes(self):
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 1], [1, 2]])
        y = np.array([0, 0, 0, 1, 1, 1])
        model = NeuralNetwork(epochs=1000).fit(X, y)
        self.assertEqual(model.predict(X).shape, y.shape)
        self.assertEqual(model.predict_proba(X).shape, (len(y), 2))
        self.assertTrue(np.all(np.isfinite(model.loss_history_)))


class MetricTests(unittest.TestCase):
    def test_regression_metric_values_and_constant_target(self):
        actual = [1, 2, 3]
        predicted = [1, 3, 2]
        self.assertAlmostEqual(mean_absolute_error(actual, predicted), 2 / 3)
        self.assertAlmostEqual(mean_squared_error(actual, predicted), 2 / 3)
        self.assertAlmostEqual(rmse(actual, predicted), np.sqrt(2 / 3))
        self.assertAlmostEqual(r2_score(actual, predicted), 0.0)
        self.assertEqual(r2_score([2, 2], [2, 2]), 1.0)
        self.assertEqual(r2_score([2, 2], [1, 2]), 0.0)

    def test_regression_metrics_validate_shapes_and_finite_values(self):
        with self.assertRaises(ValueError):
            mean_squared_error([], [])
        with self.assertRaises(ValueError):
            mean_absolute_error([1], [1, 2])
        with self.assertRaises(ValueError):
            rmse([1], [np.nan])

    def test_classification_metrics_binary_and_multiclass(self):
        actual = [1, 0, 1, 0]
        predicted = [1, 1, 0, 0]
        self.assertEqual(accuracy_score(actual, predicted), 0.5)
        self.assertEqual(precision_score(actual, predicted), 0.5)
        self.assertEqual(recall_score(actual, predicted), 0.5)
        self.assertEqual(f1_score(actual, predicted), 0.5)
        np.testing.assert_array_equal(
            confusion_matrix(["cat", "dog", "cat"], ["cat", "cat", "dog"]),
            [[1, 1], [1, 0]],
        )
        self.assertEqual(precision_score([0, 0], [0, 0]), 0.0)
        self.assertEqual(recall_score([0, 0], [0, 0]), 0.0)

    def test_classification_metrics_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            accuracy_score([], [])
        with self.assertRaises(ValueError):
            confusion_matrix([0, 1], [[0], [1]])
        with self.assertRaises(ValueError):
            accuracy_score([0, np.nan], [0, 1])


if __name__ == "__main__":
    unittest.main()
