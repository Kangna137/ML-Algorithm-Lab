from collections import Counter

import numpy as np
import pandas as pd


def _entropy(labels):
    counts = Counter(labels)
    probabilities = np.asarray(list(counts.values()), dtype=float) / len(labels)
    return float(-np.sum(probabilities * np.log2(probabilities)))


def _numeric_values(values):
    try:
        numeric = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(numeric)):
        return None
    return numeric


def _numeric_information_gain(values, labels):
    unique = np.unique(values)
    if unique.size < 2:
        return 0.0, None
    parent_entropy = _entropy(labels.tolist())
    best_gain = 0.0
    best_threshold = None
    for threshold in (unique[:-1] + unique[1:]) / 2:
        left = values <= threshold
        right = ~left
        weighted_entropy = (
            left.sum() * _entropy(labels[left].tolist())
            + right.sum() * _entropy(labels[right].tolist())
        ) / labels.size
        gain = parent_entropy - weighted_entropy
        if gain > best_gain:
            best_gain = gain
            best_threshold = float(threshold)
    return best_gain, best_threshold


def calculate_entropy(y):
    labels = np.asarray(y).reshape(-1)
    if labels.size == 0:
        raise ValueError("Cannot calculate entropy for empty labels")
    return _entropy(labels.tolist())


def information_gain(X, y, feature):
    if hasattr(X, "columns"):
        if feature not in X.columns:
            raise ValueError(f"Unknown feature: {feature}")
        values = X[feature].to_numpy()
    else:
        X = np.asarray(X, dtype=object)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if isinstance(feature, bool) or not isinstance(feature, int):
            raise ValueError("Array features must be selected by integer index")
        if feature < 0 or feature >= X.shape[1]:
            raise ValueError("Feature index is out of range")
        values = X[:, feature]

    labels = np.asarray(y).reshape(-1)
    if labels.size == 0 or values.size != labels.size:
        raise ValueError("X and y must contain the same non-zero number of samples")
    if pd.isna(values).any() or pd.isna(labels).any():
        raise ValueError("X and y cannot contain missing values")
    numeric = _numeric_values(values)
    if numeric is not None:
        return _numeric_information_gain(numeric, labels)[0]

    parent_entropy = _entropy(labels.tolist())
    child_entropy = 0.0
    for value in dict.fromkeys(values.tolist()):
        mask = values == value
        child_entropy += mask.sum() / labels.size * _entropy(labels[mask].tolist())
    return parent_entropy - child_entropy


class DecisionTree:
    """Categorical decision tree using information gain (entropy)."""

    def __init__(self, max_depth=None):
        if max_depth is not None and (
            isinstance(max_depth, bool)
            or not isinstance(max_depth, int)
            or max_depth <= 0
        ):
            raise ValueError("max_depth must be a positive integer or None")
        self.max_depth = max_depth

    @staticmethod
    def _values(X):
        names = list(X.columns) if hasattr(X, "columns") else None
        values = np.asarray(X, dtype=object)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
            raise ValueError("X must be a non-empty 2D table")
        if names is None:
            names = list(range(values.shape[1]))
        if len(set(names)) != len(names):
            raise ValueError("Feature names must be unique")
        if pd.isna(values).any():
            raise ValueError("X cannot contain missing values")
        return values, names

    @staticmethod
    def _majority(labels):
        return Counter(labels.tolist()).most_common(1)[0][0]

    def _build(self, X, y, available, depth):
        majority = self._majority(y)
        if len(set(y.tolist())) == 1 or not available:
            return majority
        if self.max_depth is not None and depth >= self.max_depth:
            return majority

        split_options = []
        for index in available:
            values = X[:, index]
            numeric = _numeric_values(values)
            if numeric is None:
                split_options.append(
                    (information_gain(X, y, index), None, False)
                )
            else:
                gain, threshold = _numeric_information_gain(numeric, y)
                split_options.append((gain, threshold, True))
        gains = [option[0] for option in split_options]
        best_position = int(np.argmax(gains))
        if gains[best_position] <= 0:
            return majority
        feature_index = available[best_position]
        _, threshold, is_numeric = split_options[best_position]
        node = {
            "feature_index": feature_index,
            "majority": majority,
            "numeric": is_numeric,
            "threshold": threshold,
            "branches": {},
        }
        if is_numeric:
            remaining = available
        else:
            remaining = available[:best_position] + available[best_position + 1 :]
        if is_numeric:
            values = np.asarray(X[:, feature_index], dtype=float)
            masks = {
                "left": values <= threshold,
                "right": values > threshold,
            }
        else:
            values = X[:, feature_index]
            masks = {
                value: values == value
                for value in dict.fromkeys(values.tolist())
            }
        for value, mask in masks.items():
            node["branches"][value] = self._build(
                X[mask], y[mask], remaining, depth + 1
            )
        return node

    def fit(self, X, y):
        X, self.feature_names_in_ = self._values(X)
        y = np.asarray(y).reshape(-1)
        if y.size != X.shape[0]:
            raise ValueError("X and y must contain the same number of samples")
        if pd.isna(y).any():
            raise ValueError("y cannot contain missing labels")
        self.tree_ = self._build(X, y, list(range(X.shape[1])), 0)
        self.n_features_in_ = X.shape[1]
        return self

    def _predict_one(self, node, sample):
        while isinstance(node, dict):
            value = sample[node["feature_index"]]
            if node["numeric"]:
                try:
                    branch = "left" if float(value) <= node["threshold"] else "right"
                except (TypeError, ValueError):
                    return node["majority"]
            else:
                branch = value
                if branch not in node["branches"]:
                    return node["majority"]
            node = node["branches"][branch]
        return node

    def predict(self, X):
        if not hasattr(self, "tree_"):
            raise RuntimeError("The model must be fitted before prediction")
        if hasattr(X, "columns"):
            if set(X.columns) != set(self.feature_names_in_):
                raise ValueError("X must contain the same features used for training")
            X = X.loc[:, self.feature_names_in_]
        values, _ = self._values(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than training data")
        return np.asarray(
            [self._predict_one(self.tree_, sample) for sample in values]
        )
