import numpy as np


def validate_inputs(actual, predicted):
    try:
        actual = np.asarray(actual, dtype=float)
        predicted = np.asarray(predicted, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Inputs must contain numeric values") from error

    if actual.size == 0 or predicted.size == 0:
        raise ValueError("Inputs cannot be empty")
    if actual.shape != predicted.shape:
        raise ValueError("Inputs must have the same shape")
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(predicted)):
        raise ValueError("Inputs must contain only finite values")

    return actual, predicted


def mean_absolute_error(actual, predicted):
    actual, predicted = validate_inputs(actual, predicted)
    return float(np.mean(np.abs(actual - predicted)))


def mean_squared_error(actual, predicted):
    actual, predicted = validate_inputs(actual, predicted)
    return float(np.mean((actual - predicted) ** 2))


def rmse(actual, predicted):
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def r2_score(actual, predicted):
    actual, predicted = validate_inputs(actual, predicted)
    residual_sum = np.sum((actual - predicted) ** 2)
    total_sum = np.sum((actual - np.mean(actual)) ** 2)

    if total_sum == 0:
        return 1.0 if residual_sum == 0 else 0.0
    return float(1 - residual_sum / total_sum)
