import hashlib
import io
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from algorithms.decision_tree import DecisionTree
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
from visualizations.plots import (
    actual_vs_predicted,
    confusion_matrix_heatmap,
    residual_plot,
    training_loss_curve,
)


ALGORITHMS = {
    "Linear Regression": "Predicts continuous values using a learned linear relationship.",
    "Logistic Regression": "Classifies between two classes using estimated probabilities.",
    "KNN": "Predicts a class from the labels of its nearest training samples.",
    "Decision Tree": "Predicts classes using categorical or numeric feature splits.",
    "Neural Network": "Uses one hidden layer to learn binary classification patterns.",
}

TASK_ALGORITHMS = {
    "Regression": ["Linear Regression"],
    "Classification": [
        "Logistic Regression",
        "KNN",
        "Decision Tree",
        "Neural Network",
    ],
}


def train_and_evaluate(X, y, task, algorithm, test_fraction=0.2, k=3):
    if isinstance(test_fraction, bool) or not isinstance(
        test_fraction, (int, float, np.number)
    ):
        raise ValueError("Test fraction must be a number between 0 and 1")
    if not np.isfinite(test_fraction) or not 0 < test_fraction < 1:
        raise ValueError("Test fraction must be between 0 and 1")

    if not hasattr(X, "iloc"):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Select at least one feature and provide non-empty data")

    y = np.asarray(y).reshape(-1)
    if y.size != X.shape[0]:
        raise ValueError("Features and target must contain the same number of rows")
    if pd.isna(y).any():
        raise ValueError("The target cannot contain missing values")
    feature_values = X.to_numpy() if hasattr(X, "to_numpy") else X
    if pd.isna(feature_values).any():
        raise ValueError("Selected features cannot contain missing values")
    if X.shape[0] < 2:
        raise ValueError("At least two rows are required for a train/test split")

    if task == "Regression" and algorithm == "Linear Regression":
        try:
            y = np.asarray(y, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("The regression target must contain numeric values") from error
        if not np.all(np.isfinite(y)):
            raise ValueError("The regression target must contain finite values")
        model = LinearRegression()
    elif task == "Classification":
        if algorithm == "Logistic Regression":
            model = LogisticRegression()
        elif algorithm == "KNN":
            model = KNN(k=k)
        elif algorithm == "Decision Tree":
            model = DecisionTree()
        elif algorithm == "Neural Network":
            model = NeuralNetwork()
        else:
            raise ValueError("Select a supported classification algorithm")
    else:
        raise ValueError("Select a supported task and algorithm combination")

    test_count = max(1, math.ceil(X.shape[0] * float(test_fraction)))
    if test_count >= X.shape[0]:
        raise ValueError("The test split must leave at least one training row")

    indices = np.random.default_rng(42).permutation(X.shape[0])
    test_indices = indices[:test_count]
    train_indices = indices[test_count:]
    if hasattr(X, "iloc"):
        X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
    else:
        X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    result = {
        "task": task,
        "algorithm": algorithm,
        "actual": y_test,
        "predictions": predictions,
        "loss_history": getattr(model, "loss_history_", None),
    }
    if task == "Regression":
        result["metrics"] = {
            "MAE": mean_absolute_error(y_test, predictions),
            "MSE": mean_squared_error(y_test, predictions),
            "RMSE": rmse(y_test, predictions),
            "R²": r2_score(y_test, predictions),
        }
    else:
        labels = list(pd.unique(y))
        result["metrics"] = {"Accuracy": accuracy_score(y_test, predictions)}
        result["class_metrics"] = [
            {
                "Class": label,
                "Precision": precision_score(y_test, predictions, pos_label=label),
                "Recall": recall_score(y_test, predictions, pos_label=label),
                "F1": f1_score(y_test, predictions, pos_label=label),
            }
            for label in labels
        ]
        result["labels"] = labels
        result["confusion_matrix"] = confusion_matrix(
            y_test, predictions, labels=labels
        )
    return result


def _show_evaluation(result):
    st.subheader(f"{result['algorithm']} results")
    if result["task"] == "Regression":
        columns = st.columns(len(result["metrics"]))
        for column, (name, value) in zip(columns, result["metrics"].items()):
            column.metric(name, f"{value:.4f}")
    else:
        st.metric("Accuracy", f"{result['metrics']['Accuracy']:.4f}")
        st.dataframe(pd.DataFrame(result["class_metrics"]), hide_index=True)

    predictions = pd.DataFrame(
        {"Actual": result["actual"], "Predicted": result["predictions"]}
    )
    st.subheader("Test-set predictions")
    st.dataframe(predictions, hide_index=True, width="stretch")

    if result["task"] == "Regression":
        figures = [
            actual_vs_predicted(result["actual"], result["predictions"]),
            residual_plot(result["actual"], result["predictions"]),
        ]
    else:
        figures = [
            confusion_matrix_heatmap(
                result["confusion_matrix"], result["labels"]
            )
        ]
    if result["loss_history"] is not None:
        figures.append(training_loss_curve(result["loss_history"]))

    for figure in figures:
        st.pyplot(figure)
        plt.close(figure)


def main():
    st.set_page_config(page_title="ML Algorithm Lab")
    st.title("ML Algorithm Lab")
    st.subheader("Custom machine-learning algorithms")

    uploaded_file = st.file_uploader("Upload a CSV dataset", type=["csv"])
    dataset = None
    if uploaded_file is None:
        st.session_state.pop("dataset_signature", None)
        st.session_state.pop("training_result", None)
    else:
        file_contents = uploaded_file.getvalue()
        file_signature = hashlib.sha256(file_contents).hexdigest()
        if st.session_state.get("dataset_signature") != file_signature:
            st.session_state.pop("training_result", None)
            st.session_state["dataset_signature"] = file_signature
        try:
            dataset = pd.read_csv(io.BytesIO(file_contents))
        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
            ValueError,
        ) as error:
            st.error(f"Could not read the uploaded CSV: {error}")
        else:
            if dataset.empty or dataset.shape[1] == 0:
                st.error("The uploaded CSV must contain at least one row and column.")
                dataset = None

    dataset_tab, training_tab, evaluation_tab = st.tabs(
        ["Dataset Explorer", "Model Training", "Evaluation"]
    )

    with dataset_tab:
        if dataset is None:
            st.info("Upload a non-empty CSV file to explore and train a model.")
        else:
            st.subheader("CSV preview")
            st.dataframe(dataset.head(10), width="stretch")

            st.subheader("Dataset statistics")
            left, middle, right = st.columns(3)
            left.metric("Rows", dataset.shape[0])
            middle.metric("Columns", dataset.shape[1])
            right.metric("Missing values", int(dataset.isna().sum().sum()))
            st.dataframe(
                dataset.describe(include="all").transpose(),
                width="stretch",
            )

    with training_tab:
        if dataset is None:
            st.info("Upload a valid CSV dataset to configure model training.")
        elif dataset.shape[1] < 2:
            st.error("The dataset needs at least one feature column and one target column.")
        else:
            target = st.selectbox("Target column", list(dataset.columns))
            features = st.multiselect(
                "Feature columns",
                [column for column in dataset.columns if column != target],
                default=[column for column in dataset.columns if column != target],
            )
            task = st.selectbox("Task type", list(TASK_ALGORITHMS))
            algorithm = st.selectbox("Algorithm", TASK_ALGORITHMS[task])
            st.caption(ALGORITHMS[algorithm])
            test_percent = st.slider(
                "Test set size (%)", min_value=10, max_value=50, value=20, step=5
            )
            k = 3
            if algorithm == "KNN":
                train_rows = dataset.shape[0] - math.ceil(
                    dataset.shape[0] * test_percent / 100
                )
                max_k = min(20, max(1, train_rows))
                k = st.slider(
                    "Number of neighbours (k)",
                    min_value=1,
                    max_value=max_k,
                    value=min(3, max_k),
                )

            if st.button("Train and evaluate"):
                try:
                    if not features:
                        raise ValueError("Select at least one feature column")
                    selected_features = dataset.loc[:, features]
                    target_values = dataset.loc[:, target]
                    result = train_and_evaluate(
                        selected_features,
                        target_values,
                        task,
                        algorithm,
                        test_fraction=test_percent / 100,
                        k=k,
                    )
                except (TypeError, ValueError, FloatingPointError, OverflowError) as error:
                    st.error(f"Training could not be completed: {error}")
                else:
                    result["target"] = target
                    st.session_state["training_result"] = result
                    st.success("Model trained and evaluated successfully.")

    with evaluation_tab:
        result = st.session_state.get("training_result")
        if result is None:
            st.info("Train a model to view its metrics, predictions, and plots.")
        else:
            _show_evaluation(result)


if __name__ == "__main__":
    main()
