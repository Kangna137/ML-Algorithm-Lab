<div align="center">

# 🧪 ML Algorithm Lab

**Five machine-learning algorithms, implemented from scratch — with an interactive dashboard to explore, train, and evaluate them.**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge)

[Features](#-features) •
[Screenshots](#-screenshots) •
[Algorithms](#-algorithms) •
[Installation](#-installation) •
[Usage](#-launch-the-dashboard) •
[Tests](#-tests)

<img src="assets/01-dataset-explorer.png" alt="ML Algorithm Lab dashboard" width="85%">

</div>

---

## 📖 About

**ML Algorithm Lab** is a small educational project featuring five machine-learning algorithms built **from scratch** with NumPy. A Streamlit dashboard lets you explore CSV files, train the supported models, and review test-set results.

> 💡 The custom models are **not** replaced with scikit-learn estimators — every algorithm is hand-written.

---

## ✨ Features

| | Feature |
|---|---|
| 📂 | **Upload & preview** CSV datasets, with basic descriptive statistics |
| 🎯 | **Configure** feature columns, target, task type, algorithm, and test-set size |
| 🏋️ | **Train** a custom model and inspect held-out predictions and evaluation metrics |
| 📊 | **Visualize** regression plots, classification confusion matrices, and training-loss curves |
| 🧩 | **Reuse** modular regression, classification, and visualization code |

---

## 📸 Screenshots

### 1️⃣ Dataset Explorer
Upload a CSV and preview the data instantly.

<p align="center">
  <img src="assets/01-dataset-explorer.png" alt="CSV preview" width="85%">
</p>

Get row/column counts, missing values, and descriptive statistics at a glance.

<p align="center">
  <img src="assets/02-dataset-statistics.png" alt="Dataset statistics" width="85%">
</p>

### 2️⃣ Model Training
Pick a target, features, task type, algorithm, and test-set size — then hit **Train and evaluate**.

<p align="center">
  <img src="assets/03-model-training.png" alt="Model training configuration" width="85%">
</p>

### 3️⃣ Evaluation
Review MAE, MSE, RMSE, R², and test-set predictions.

<p align="center">
  <img src="assets/04-evaluation-metrics.png" alt="Evaluation metrics" width="85%">
</p>

### 4️⃣ Visual Diagnostics
Actual-vs-predicted and residual plots show how well the model fits.

<p align="center">
  <img src="assets/05-regression-plots.png" alt="Actual vs predicted and residual plots" width="85%">
</p>

The training-loss curve shows gradient descent converging over epochs.

<p align="center">
  <img src="assets/06-training-loss.png" alt="Training loss curve" width="85%">
</p>

---

## 🧠 Algorithms

| Algorithm | Task | Description |
|---|---|---|
| 📈 **Linear Regression** | Regression | Numeric-feature regression using gradient descent |
| 🔀 **Logistic Regression** | Binary classification | Classification using logistic probabilities |
| 📍 **KNN** | Classification | Numeric-feature classification using scaled Euclidean distance |
| 🌳 **Decision Tree** | Classification | Categorical splits and numeric thresholds, selected by information gain |
| 🕸️ **Neural Network** | Binary classification | One hidden ReLU layer |

> [!NOTE]
> - Logistic Regression and the Neural Network currently require **exactly two** target classes.
> - KNN and the Decision Tree can classify **more than two** classes.
> - Linear Regression is the **only** regression model.

---

## 🛠️ Technologies

`Python` · `NumPy` · `pandas` · `Matplotlib` · `Seaborn` · `Streamlit`

---

## 🗂️ Project Structure

```text
ML_Implementation/
|-- algorithms/             # Custom model implementations
|-- evaluation/             # Regression and classification metrics
|-- tests/                  # Algorithm, metric, and dashboard tests
|-- visualizations/         # Plot functions and visualization tests
|-- assets/                 # README screenshots
|-- app.py                  # Streamlit dashboard
|-- requirements.txt
`-- README.md
```

---

## ⚙️ Installation

From the project directory, create and activate a virtual environment, then install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> [!TIP]
> If PowerShell blocks activation, run the commands using `.venv\Scripts\python.exe` instead of activating the environment.

---

## 🚀 Launch the Dashboard

```powershell
streamlit run app.py
```

Then open **http://localhost:8501** and:

1. 📂 **Upload** a CSV file
2. 🎯 **Choose** a target and one or more features
3. 🧮 **Select** the task and algorithm
4. ✂️ **Set** the test-set percentage
5. ▶️ Click **Train and evaluate**

> [!IMPORTANT]
> Features used by all algorithms **except the Decision Tree** must be numeric.

---

## ✅ Tests

Run all algorithm, metric, dashboard, and visualization tests from the project root:

```powershell
python -m unittest discover -v
```

---

<div align="center">

⭐ If you find this project useful, consider giving it a star!

</div>
