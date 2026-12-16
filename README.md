# 🧪 ML Algorithm Lab

![Python checks](https://github.com/Kangna137/ML-Algorithm-Lab/actions/workflows/python-checks.yml/badge.svg)

**An educational machine-learning project featuring five algorithms implemented from scratch with NumPy, supported by an interactive Streamlit dashboard for dataset exploration, training, evaluation, and visualization.**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=flat-square)

---

## Overview

ML Algorithm Lab is designed to make core machine-learning workflows easier to understand. The algorithms are custom implementations using NumPy rather than wrappers around Scikit-learn estimators.

The Streamlit interface lets users upload a CSV, inspect the dataset, configure a task, train a selected model, and review evaluation results.

## Algorithms

| Algorithm | Task | Implementation focus |
|---|---|---|
| Linear Regression | Regression | Numeric features and gradient descent |
| Logistic Regression | Binary classification | Logistic probabilities |
| K-Nearest Neighbors | Classification | Scaled Euclidean distance |
| Decision Tree | Classification | Categorical splits and numeric thresholds using information gain |
| Neural Network | Binary classification | One hidden ReLU layer |

### Current implementation constraints

- Logistic Regression and the Neural Network currently support exactly two target classes.
- KNN and Decision Tree support multiclass classification.
- Linear Regression is the regression model.
- Features for all algorithms except Decision Tree must be numeric.

## Features

- Upload and preview CSV datasets.
- Inspect dataset dimensions, missing values, and descriptive statistics.
- Select feature columns and target.
- Configure task, algorithm, and test-set size.
- Train custom models.
- Review held-out predictions and evaluation metrics.
- Visualize regression diagnostics, confusion matrices, and training-loss curves.
- Run automated tests.

## Screenshots

The repository's `assets/` directory contains dashboard screenshots. They are embedded below when the image files are present:

![Dataset Explorer](assets/01-dataset-explorer.png)
![Dataset Statistics](assets/02-dataset-statistics.png)
![Model Training](assets/03-model-training.png)
![Evaluation Metrics](assets/04-evaluation-metrics.png)
![Regression Plots](assets/05-regression-plots.png)
![Training Loss](assets/06-training-loss.png)

## Technology

Python · NumPy · Pandas · Matplotlib · Seaborn · Streamlit

## Project Structure

```text
ML_Implementation/
├── algorithms/       # Custom algorithm implementations
├── evaluation/       # Regression and classification metrics
├── tests/            # Algorithm, metric, and dashboard tests
├── visualizations/   # Plotting functions
├── assets/           # README screenshots
├── app.py            # Streamlit dashboard
├── requirements.txt
└── README.md
```

## Installation

From the repository's project directory:

```powershell
py -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, use the environment's Python executable directly.

## Run the dashboard

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal (Streamlit's default is `http://localhost:8501`).

Typical workflow:

1. Upload a CSV file.
2. Select the target and feature columns.
3. Choose the task and algorithm.
4. Set the test-set percentage.
5. Train and evaluate.
6. Review metrics, predictions, and visualizations.

## Authentication, credentials, and tokens

**The current application does not implement user authentication.** There is no login or registration screen, password handling, user account store, API key, access token, refresh token, or token-validation middleware in the application code.

The current request and data flow is:

1. A user opens the Streamlit app. Streamlit creates and manages the app session; the project does not implement its own login handshake.
2. The user uploads a CSV through `st.file_uploader` in `app.py`.
3. The app reads the uploaded bytes with `uploaded_file.getvalue()`, calculates a SHA-256 digest to detect a changed upload, and parses the CSV with Pandas.
4. The selected features and target are passed to `train_and_evaluate()`; the selected NumPy-based model is fitted and evaluated.
5. The evaluation result is placed in `st.session_state["training_result"]` and displayed in the Evaluation tab.

The SHA-256 value in this flow is only a dataset-change fingerprint. **It is not an authentication token, password hash, or proof of user identity.** Streamlit session state is used to retain the current training result during the app session; it is not a user database.

No application credentials or tokens are currently read, generated, stored, refreshed, or validated. The code does not explicitly save uploaded CSV files to a project database or permanent file store. Hosting providers and the Streamlit runtime may have their own operational logging and retention behavior, which is outside this repository's code.

### Deployment security note

The current app is suitable as an educational dashboard, not as a multi-user system with private accounts or access-controlled datasets. If it is deployed publicly and access must be restricted, add authentication at the hosting/platform layer or integrate a maintained identity provider. Keep secrets in the deployment platform's secret manager or environment configuration; never commit passwords, private keys, or access tokens to the repository. Add per-user authorization and data isolation before supporting private multi-user workflows.

## Run tests

From the project root:

```powershell
python -m unittest discover -s tests -v
python -m unittest visualizations.test_plots -v
```

## Scope and limitations

This is an educational implementation intended to demonstrate algorithm mechanics and model workflows. It is not presented as a production AutoML system. Check each algorithm's supported task and input requirements before training.

---

If you find this project interesting, feel free to explore the code and share feedback.
