# Lab 3 - Part A: Regression

## Scope
This folder implements **Problem Statement 1 (Regression)** from the lab handout:
predict California districts' median house value using the numeric housing features.

The implementation compares four variants:
1. Batch Gradient Descent - ordinary linear regression
2. Stochastic Gradient Descent (SGD) - ordinary linear regression
3. Batch Proximal Gradient Descent - L1-regularized linear regression
4. SGD - L1-regularized linear regression

## 1. Prepare the dataset
Download the California Houses prices CSV using the dataset link in the lab PDF.
Place the CSV in this folder and name it:

`california_housing.csv`

The target column must represent median house value. The script automatically
recognizes common names such as `median_house_value` and `Median House Value`.
If the target has another name, pass it explicitly using `--target`.

Only numeric predictor columns are used. Missing numeric feature values are
replaced by the median calculated from the training set.

## 2. Install dependencies

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

Linux/macOS:
```bash
source .venv/bin/activate
```

Then:
```bash
pip install -r requirements.txt
```

## 3. Run

```bash
python regression.py --data california_housing.csv
```

If the target column has a non-standard name:
```bash
python regression.py --data california_housing.csv --target "your target column"
```

## 4. Output files
The script creates `regression_results/` containing:
- `model_comparison.csv`: validation and test MSE and R-squared for all four variants.
- `sample_inference.json`: one test example, its actual value and four predictions.
- `experiment_settings.json`: split, features and selected hyperparameters.
- `best_model_actual_vs_predicted.png`: actual-versus-predicted plot for the model
  with the lowest test MSE (descriptive only; model tuning is done on validation data).

## 5. Methodology
- Split the dataset into 70% training, 15% validation and 15% testing using seed 42.
- Fit median imputation and feature standardization using training data only.
- Standardize the target using training mean and standard deviation to stabilize
  gradient descent. Convert predictions back to the original target units before
  reporting metrics.
- Use validation MSE to select SGD learning rates and L1 regularization strengths.
- Use the test set only for final evaluation.

### Batch gradient descent
Calculates the gradient using all training examples before each weight update.

### Stochastic gradient descent
Shuffles the training examples and updates the weights after each individual example.
Its learning rate decreases gradually during training.

### L1 regularization
The objective is:

`MSE + alpha * sum(abs(feature coefficients))`

The intercept is not penalized. Batch L1 uses proximal gradient descent (soft-thresholding);
SGD L1 uses the L1 subgradient.

## 6. Metrics
- **MSE**: average squared prediction error. Lower is better.
- **R-squared (R²)**: proportion of target variance explained by the model.
  A value closer to 1 is better; it can be negative on unseen data.
