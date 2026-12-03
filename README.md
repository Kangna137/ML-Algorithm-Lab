# ML Algorithm Lab

ML Algorithm Lab is a small educational project with five machine-learning
algorithms implemented from scratch. It includes a Streamlit dashboard for
exploring CSV files, training supported models, and reviewing test-set results.
The custom models are not replaced with scikit-learn estimators.

## Features

- Upload and preview CSV datasets, including basic descriptive statistics.
- Select feature columns, a target, a task, an algorithm, and a test-set size.
- Train a custom model and inspect held-out predictions and evaluation metrics.
- View regression plots, classification confusion matrices, and available
  training-loss curves.
- Reusable regression, classification, and visualization modules.

## Algorithms

- **Linear Regression**: numeric-feature regression using gradient descent.
- **Logistic Regression**: binary classification using logistic probabilities.
- **KNN**: numeric-feature classification using scaled Euclidean distance.
- **Decision Tree**: classification with categorical splits and numeric
  thresholds, selected using information gain.
- **Neural Network**: binary classification with one hidden ReLU layer.

The current logistic regression and neural network implementations require
exactly two target classes. KNN and the decision tree can classify more than
two classes. Linear regression is the only regression model.

## Technologies

Python, NumPy, pandas, Matplotlib, Seaborn, and Streamlit.

## Project structure

```text
ML_Implementation/
|-- algorithms/             # Custom model implementations
|-- evaluation/             # Regression and classification metrics
|-- tests/                  # Algorithm, metric, and dashboard tests
|-- visualizations/         # Plot functions and visualization tests
|-- app.py                  # Streamlit dashboard
|-- requirements.txt
`-- README.md
```

## Installation

From the project directory, create and activate a virtual environment, then
install the listed dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run the commands using
`.venv\Scripts\python.exe` instead of activating the environment.

## Launch the dashboard

```powershell
streamlit run app.py
```

Upload a CSV, choose a target and one or more features, select the task and
algorithm, set the test-set percentage, and choose **Train and evaluate**.
Features used by all algorithms except the decision tree must be numeric.

## Tests

Run all algorithm, metric, dashboard, and visualization tests from the project
root:

```powershell
python -m unittest discover -v
```

## Dashboard screenshot

Add a screenshot of the running dashboard here before publishing the project.
