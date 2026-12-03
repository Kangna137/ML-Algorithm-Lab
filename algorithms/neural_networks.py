import numpy as np
import pandas as pd


def relu(values):
    return np.maximum(0, values)


def sigmoid(values):
    values = np.clip(values, -500, 500)
    return 1 / (1 + np.exp(-values))


class NeuralNetwork:
    """One-hidden-layer binary classifier trained with backpropagation."""

    def __init__(
        self,
        hidden_units=4,
        learning_rate=0.01,
        epochs=1000,
        random_state=42,
    ):
        if isinstance(hidden_units, bool) or not isinstance(hidden_units, int) or hidden_units <= 0:
            raise ValueError("hidden_units must be a positive integer")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a positive finite number")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        self.hidden_units = hidden_units
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.random_state = random_state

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

    def _forward(self, X):
        z1 = X @ self.W1_ + self.b1_
        a1 = relu(z1)
        z2 = a1 @ self.W2_ + self.b2_
        return z1, a1, sigmoid(z2)

    def fit(self, X, y):
        X = self._features(X)
        y = np.asarray(y).reshape(-1)
        if y.size != X.shape[0]:
            raise ValueError("X and y must contain the same number of samples")
        if pd.isna(y).any():
            raise ValueError("y cannot contain missing labels")
        self.classes_ = np.unique(y)
        if self.classes_.size != 2:
            raise ValueError("NeuralNetwork requires exactly two classes")
        y_encoded = (y == self.classes_[1]).astype(float).reshape(-1, 1)

        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        X_scaled = (X - self.mean_) / self.scale_
        generator = np.random.default_rng(self.random_state)
        self.W1_ = generator.standard_normal(
            (X.shape[1], self.hidden_units)
        ) * np.sqrt(2 / X.shape[1])
        self.b1_ = np.zeros((1, self.hidden_units))
        self.W2_ = generator.standard_normal((self.hidden_units, 1)) * np.sqrt(
            1 / self.hidden_units
        )
        self.b2_ = np.zeros((1, 1))
        self.loss_history_ = []

        for _ in range(self.epochs):
            z1, a1, probabilities = self._forward(X_scaled)
            dZ2 = probabilities - y_encoded
            dW2 = a1.T @ dZ2 / y.size
            db2 = dZ2.mean(axis=0, keepdims=True)
            dA1 = dZ2 @ self.W2_.T
            dZ1 = dA1 * (z1 > 0)
            dW1 = X_scaled.T @ dZ1 / y.size
            db1 = dZ1.mean(axis=0, keepdims=True)

            self.W1_ -= self.learning_rate * dW1
            self.b1_ -= self.learning_rate * db1
            self.W2_ -= self.learning_rate * dW2
            self.b2_ -= self.learning_rate * db2

            logits = self._forward_logits(X_scaled)
            loss = np.mean(np.logaddexp(0, logits) - y_encoded * logits)
            self.loss_history_.append(float(loss))

        self.n_features_in_ = X.shape[1]
        return self

    def _forward_logits(self, X):
        return relu(X @ self.W1_ + self.b1_) @ self.W2_ + self.b2_

    def predict_proba(self, X):
        if not hasattr(self, "W1_"):
            raise RuntimeError("The model must be fitted before prediction")
        X = self._features(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than training data")
        probabilities = self._forward((X - self.mean_) / self.scale_)[2].ravel()
        return np.column_stack((1 - probabilities, probabilities))

    def predict(self, X):
        positive = self.predict_proba(X)[:, 1] >= 0.5
        return np.where(positive, self.classes_[1], self.classes_[0])
