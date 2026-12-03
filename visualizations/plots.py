
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


sns.set_theme(style="whitegrid")


def actual_vs_predicted(actual, predicted):

    try:
        actual = np.asarray(actual, dtype=float).ravel()
        predicted = np.asarray(predicted, dtype=float).ravel()
    except (TypeError, ValueError) as error:
        raise ValueError("Inputs must contain numeric values") from error

    if actual.size == 0 or actual.shape != predicted.shape:
        raise ValueError("Inputs must have the same non-empty shape")
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(predicted)):
        raise ValueError("Inputs must contain only finite values")

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.scatterplot(
        x=actual,
        y=predicted,
        ax=ax,
        s=80
    )

    minimum = min(actual.min(), predicted.min())
    maximum = max(actual.max(), predicted.max())

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    ax.set_title("Actual vs Predicted")
    ax.set_xlabel("Actual Values")
    ax.set_ylabel("Predicted Values")

    fig.tight_layout()

    return fig


def residual_plot(actual, predicted):

    try:
        actual = np.asarray(actual, dtype=float).ravel()
        predicted = np.asarray(predicted, dtype=float).ravel()
    except (TypeError, ValueError) as error:
        raise ValueError("Inputs must contain numeric values") from error

    if actual.size == 0 or actual.shape != predicted.shape:
        raise ValueError("Inputs must have the same non-empty shape")
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(predicted)):
        raise ValueError("Inputs must contain only finite values")

    residuals = actual - predicted

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.scatterplot(
        x=predicted,
        y=residuals,
        ax=ax,
        s=80
    )

    ax.axhline(y=0, linestyle="--")

    ax.set_title("Residual Plot")
    ax.set_xlabel("Predicted Values")
    ax.set_ylabel("Residuals")

    fig.tight_layout()

    return fig


def confusion_matrix_heatmap(matrix, class_labels=None):

    try:
        matrix = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Confusion matrix must contain numeric values") from error

    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[0] != matrix.shape[1]
    ):
        raise ValueError("Confusion matrix must be a non-empty square matrix")
    if not np.issubdtype(matrix.dtype, np.number) or not np.all(np.isfinite(matrix)):
        raise ValueError("Confusion matrix must contain finite numeric values")

    if class_labels is None:
        class_labels = [str(i) for i in range(matrix.shape[0])]

    if len(class_labels) != matrix.shape[0]:
        raise ValueError("Number of labels must match matrix dimensions")

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="g",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
        ax=ax
    )

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    fig.tight_layout()

    return fig


def training_loss_curve(loss_history):

    try:
        loss_history = np.asarray(loss_history, dtype=float).ravel()
    except (TypeError, ValueError) as error:
        raise ValueError("Loss history must contain numeric values") from error

    if loss_history.size == 0:
        raise ValueError("Loss history cannot be empty")
    if not np.all(np.isfinite(loss_history)):
        raise ValueError("Loss history must contain only finite values")

    fig, ax = plt.subplots(figsize=(8, 5))

    epochs = np.arange(1, len(loss_history) + 1)

    sns.lineplot(
        x=epochs,
        y=loss_history,
        ax=ax,
        marker="o"
    )

    ax.set_title("Training Loss Curve")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss")

    fig.tight_layout()

    return fig


def feature_importance_plot(importances, feature_names, top_n=None):

    try:
        importances = np.asarray(importances, dtype=float).ravel()
    except (TypeError, ValueError) as error:
        raise ValueError("Importances must contain numeric values") from error
    feature_names = np.asarray(feature_names)

    if importances.size == 0:
        raise ValueError("Importances cannot be empty")
    if feature_names.ndim != 1 or feature_names.size == 0:
        raise ValueError("Feature names must be a non-empty one-dimensional sequence")
    if importances.size != feature_names.size:
        raise ValueError("Feature names and importances must match")
    if not np.all(np.isfinite(importances)):
        raise ValueError("Importances must contain finite values")
    if top_n is not None and (
        isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0
    ):
        raise ValueError("top_n must be a positive integer")

    indices = np.argsort(importances, kind="stable")

    if top_n is not None:
        indices = indices[-top_n:]
    indices = indices[::-1]

    sorted_importances = importances[indices]
    sorted_features = feature_names[indices]

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.barplot(
        x=sorted_importances,
        y=sorted_features,
        ax=ax
    )

    ax.set_title("Feature Importance")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Features")

    fig.tight_layout()

    return fig
