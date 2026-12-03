import numpy as np
import pandas as pd


def distance(left, right):
    return float(np.linalg.norm(np.asarray(left, dtype=float) - np.asarray(right, dtype=float)))


def majority_vote(neighbours):
    labels = [label for _, label in neighbours]
    if not labels:
        raise ValueError("At least one neighbour is required")
    return max(labels, key=labels.count)


class KNN:
    """K-nearest-neighbours classifier using scaled Euclidean distance."""

    def __init__(self, k=3):
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")
        self.k = k

    @staticmethod
    def _features(X):
        try:
            X = np.asarray(X, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("X must contain numeric values") from error
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a non-empty 2D array")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        return X

    def fit(self, X, y):
        X = self._features(X)
        y = np.asarray(y).reshape(-1)
        if y.size != X.shape[0]:
            raise ValueError("X and y must contain the same number of samples")
        if self.k > y.size:
            raise ValueError("k cannot exceed the number of training samples")
        if pd.isna(y).any():
            raise ValueError("y cannot contain missing labels")

        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        self.X_train_ = (X - self.mean_) / self.scale_
        self.y_train_ = y
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        if not hasattr(self, "X_train_"):
            raise RuntimeError("The model must be fitted before prediction")
        X = self._features(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than training data")
        X = (X - self.mean_) / self.scale_
        predictions = []
        for sample in X:
            distances = np.linalg.norm(self.X_train_ - sample, axis=1)
            nearest = np.argsort(distances, kind="stable")[: self.k]
            neighbours = list(zip(distances[nearest], self.y_train_[nearest]))
            predictions.append(majority_vote(neighbours))
        return np.asarray(predictions, dtype=self.y_train_.dtype)
