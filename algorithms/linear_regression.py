import numpy as np


class LinearRegression:
    """Linear regression trained with full-batch gradient descent."""

    def __init__(self, learning_rate=0.01, epochs=1000):
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a positive finite number")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        self.learning_rate = learning_rate
        self.epochs = epochs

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
        try:
            y = np.asarray(y, dtype=float).reshape(-1)
        except (TypeError, ValueError) as error:
            raise ValueError("y must contain numeric values") from error
        if y.size != X.shape[0]:
            raise ValueError("X and y must contain the same number of samples")
        if not np.all(np.isfinite(y)):
            raise ValueError("y must contain only finite values")

        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        X_scaled = (X - self.mean_) / self.scale_
        self.coef_ = np.zeros(X.shape[1], dtype=float)
        self.intercept_ = 0.0
        self.loss_history_ = []

        for _ in range(self.epochs):
            errors = X_scaled @ self.coef_ + self.intercept_ - y
            self.coef_ -= self.learning_rate * (2 * X_scaled.T @ errors) / y.size
            self.intercept_ -= self.learning_rate * 2 * errors.mean()
            updated_errors = X_scaled @ self.coef_ + self.intercept_ - y
            self.loss_history_.append(float(np.mean(updated_errors**2)))

        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise RuntimeError("The model must be fitted before prediction")
        X = self._features(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than training data")
        X_scaled = (X - self.mean_) / self.scale_
        return X_scaled @ self.coef_ + self.intercept_
