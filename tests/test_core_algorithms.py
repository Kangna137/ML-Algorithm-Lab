import unittest

import numpy as np

from algorithms.decision_tree import DecisionTree, calculate_entropy, information_gain
from algorithms.knn import KNN, distance, majority_vote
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


class LinearRegressionTests(unittest.TestCase):
    def test_learns_simple_linear_relationship(self):
        X = np.arange(1, 8, dtype=float).reshape(-1, 1)
        y = 3 * X.ravel() + 2
        model = LinearRegression(learning_rate=0.05, epochs=1200).fit(X, y)
        np.testing.assert_allclose(model.predict([[8]])[0], 26, atol=0.1)
        self.assertLess(model.loss_history_[-1], model.loss_history_[0])

    def test_rejects_invalid_shapes_and_unfitted_prediction(self):
        with self.assertRaises(ValueError):
            LinearRegression().fit([[1], [2]], [1])
        with self.assertRaises(RuntimeError):
            LinearRegression().predict([[1]])


class LogisticRegressionTests(unittest.TestCase):
    def test_binary_classification_and_probabilities(self):
        X = np.array([[-3], [-2], [-1], [1], [2], [3]], dtype=float)
        y = np.array(["low", "low", "low", "high", "high", "high"])
        model = LogisticRegression(learning_rate=0.2, epochs=1200).fit(X, y)
        np.testing.assert_array_equal(model.predict(X), y)
        probabilities = model.predict_proba(X)
        self.assertEqual(probabilities.shape, (6, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_rejects_more_than_two_classes(self):
        with self.assertRaises(ValueError):
            LogisticRegression().fit([[0], [1], [2]], [0, 1, 2])


class KNNTests(unittest.TestCase):
    def test_predicts_nearest_class(self):
        X = [[0], [1], [9], [10]]
        y = ["left", "left", "right", "right"]
        model = KNN(k=3).fit(X, y)
        np.testing.assert_array_equal(model.predict([[0.2], [9.8]]), ["left", "right"])

    def test_helpers_and_invalid_k(self):
        self.assertAlmostEqual(distance([0, 0], [3, 4]), 5.0)
        self.assertEqual(majority_vote([(1, "a"), (2, "b"), (3, "a")]), "a")
        with self.assertRaises(ValueError):
            KNN(k=0)
        with self.assertRaises(ValueError):
            KNN(k=4).fit([[0], [1], [2]], [0, 1, 1])


class DecisionTreeTests(unittest.TestCase):
    def test_learns_numeric_threshold(self):
        X = np.array([[0], [1], [8], [9]], dtype=float)
        y = np.array(["small", "small", "large", "large"])
        model = DecisionTree().fit(X, y)
        np.testing.assert_array_equal(model.predict([[0.5], [8.5]]), ["small", "large"])

    def test_learns_categorical_split_and_handles_unknown_value(self):
        X = np.array([["sunny"], ["sunny"], ["rain"], ["rain"]], dtype=object)
        y = np.array(["dry", "dry", "wet", "wet"])
        model = DecisionTree().fit(X, y)
        np.testing.assert_array_equal(model.predict([["sunny"], ["rain"]]), ["dry", "wet"])
        self.assertIn(model.predict([["snow"]])[0], y)

    def test_entropy_and_information_gain(self):
        self.assertAlmostEqual(calculate_entropy([0, 0, 1, 1]), 1.0)
        gain = information_gain(np.array([[0], [0], [1], [1]]), [0, 0, 1, 1], 0)
        self.assertAlmostEqual(gain, 1.0)


class NeuralNetworkTests(unittest.TestCase):
    def test_learns_simple_binary_pattern_reproducibly(self):
        X = np.array([[-3], [-2], [-1], [1], [2], [3]], dtype=float)
        y = np.array([0, 0, 0, 1, 1, 1])
        first = NeuralNetwork(hidden_units=4, learning_rate=0.05, epochs=1500).fit(X, y)
        second = NeuralNetwork(hidden_units=4, learning_rate=0.05, epochs=1500).fit(X, y)
        np.testing.assert_array_equal(first.predict(X), y)
        np.testing.assert_allclose(first.predict_proba(X), second.predict_proba(X))
        self.assertLess(first.loss_history_[-1], first.loss_history_[0])

    def test_rejects_non_binary_targets(self):
        with self.assertRaises(ValueError):
            NeuralNetwork().fit([[0], [1], [2]], [0, 1, 2])


class MetricTests(unittest.TestCase):
    def test_regression_metrics(self):
        actual = [1, 2, 3]
        predicted = [1, 2, 2]
        self.assertAlmostEqual(mean_absolute_error(actual, predicted), 1 / 3)
        self.assertAlmostEqual(mean_squared_error(actual, predicted), 1 / 3)
        self.assertAlmostEqual(rmse(actual, predicted), np.sqrt(1 / 3))
        self.assertAlmostEqual(r2_score(actual, predicted), 0.5)

    def test_classification_metrics(self):
        actual = [0, 0, 1, 1]
        predicted = [0, 1, 1, 1]
        self.assertEqual(accuracy_score(actual, predicted), 0.75)
        self.assertAlmostEqual(precision_score(actual, predicted, pos_label=1), 2 / 3)
        self.assertEqual(recall_score(actual, predicted, pos_label=1), 1.0)
        self.assertEqual(f1_score(actual, predicted, pos_label=1), 0.8)
        np.testing.assert_array_equal(
            confusion_matrix(actual, predicted, labels=[0, 1]),
            np.array([[1, 1], [0, 2]]),
        )

    def test_metrics_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            mean_squared_error([1, np.nan], [1, 2])
        with self.assertRaises(ValueError):
            accuracy_score([0, 1], [0])


if __name__ == "__main__":
    unittest.main()
