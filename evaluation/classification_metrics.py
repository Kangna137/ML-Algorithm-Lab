import numpy as np
import pandas as pd


def validate_inputs(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Inputs must be one-dimensional")
    if actual.size == 0 or predicted.size == 0:
        raise ValueError("Inputs cannot be empty")
    if actual.shape != predicted.shape:
        raise ValueError("Inputs must have the same length")
    if pd.isna(actual).any() or pd.isna(predicted).any():
        raise ValueError("Inputs cannot contain missing labels")

    return actual, predicted


def _contains(labels, candidate):
    return any(label == candidate for label in labels)


def _labels_from(actual, predicted):
    labels = []
    for value in list(actual) + list(predicted):
        if not _contains(labels, value):
            labels.append(value)
    return labels


def accuracy_score(actual, predicted):
    actual, predicted = validate_inputs(actual, predicted)
    return float(np.mean(actual == predicted))


def precision_score(actual, predicted, pos_label=1):
    actual, predicted = validate_inputs(actual, predicted)
    true_positive = np.sum((actual == pos_label) & (predicted == pos_label))
    predicted_positive = np.sum(predicted == pos_label)
    if predicted_positive == 0:
        return 0.0
    return float(true_positive / predicted_positive)


def recall_score(actual, predicted, pos_label=1):
    actual, predicted = validate_inputs(actual, predicted)
    true_positive = np.sum((actual == pos_label) & (predicted == pos_label))
    actual_positive = np.sum(actual == pos_label)
    if actual_positive == 0:
        return 0.0
    return float(true_positive / actual_positive)


def f1_score(actual, predicted, pos_label=1):
    precision = precision_score(actual, predicted, pos_label=pos_label)
    recall = recall_score(actual, predicted, pos_label=pos_label)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def confusion_matrix(actual, predicted, labels=None):
    actual, predicted = validate_inputs(actual, predicted)
    labels = _labels_from(actual, predicted) if labels is None else list(labels)

    if not labels:
        raise ValueError("At least one class label is required")
    if any(_contains(labels[:index], label) for index, label in enumerate(labels)):
        raise ValueError("Class labels must be unique")
    observed = _labels_from(actual, predicted)
    if any(not _contains(labels, label) for label in observed):
        raise ValueError("Class labels must include all observed values")

    label_indices = {label: index for index, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for actual_value, predicted_value in zip(actual, predicted):
        matrix[
            label_indices[actual_value], label_indices[predicted_value]
        ] += 1
    return matrix
