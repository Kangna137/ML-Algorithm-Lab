import numpy as np
import pandas as pd


def sigmoid(values):
    values = np.clip(values, -500, 500)
    return 1 / (1 + np.exp(-values))


class LogisticRegression:
    """Binary logistic regression trained with gradient descent."""

    def __init__(self, learning_rate=0.1, epochs=1000, threshold=0.5):
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a positive finite number")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        if not np.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.threshold = threshold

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
        if pd.isna(y).any():
            raise ValueError("y cannot contain missing labels")
        self.classes_ = np.unique(y)
        if self.classes_.size != 2:
            raise ValueError("LogisticRegression requires exactly two classes")
        y_encoded = (y == self.classes_[1]).astype(float)

        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        X_scaled = (X - self.mean_) / self.scale_
        self.coef_ = np.zeros(X.shape[1], dtype=float)
        self.intercept_ = 0.0
        self.loss_history_ = []

        for _ in range(self.epochs):
            probabilities = sigmoid(X_scaled @ self.coef_ + self.intercept_)
            errors = probabilities - y_encoded
            self.coef_ -= self.learning_rate * (X_scaled.T @ errors) / y.size
            self.intercept_ -= self.learning_rate * errors.mean()
            logits = X_scaled @ self.coef_ + self.intercept_
            loss = np.mean(np.logaddexp(0, logits) - y_encoded * logits)
            self.loss_history_.append(float(loss))

        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        if not hasattr(self, "coef_"):
            raise RuntimeError("The model must be fitted before prediction")
        X = self._features(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than training data")
        positive_probability = sigmoid(
            ((X - self.mean_) / self.scale_) @ self.coef_ + self.intercept_
        )
        return np.column_stack((1 - positive_probability, positive_probability))

    def predict(self, X):
        positive = self.predict_proba(X)[:, 1] >= self.threshold
        return np.where(positive, self.classes_[1], self.classes_[0])
