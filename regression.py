"""
Lab 3 - Part A | Problem Statement 1: Regression
California house-value prediction using:
1) Batch Gradient Descent (ordinary linear regression)
2) Stochastic Gradient Descent (ordinary linear regression)
3) Batch Proximal Gradient Descent (L1 / Lasso regression)
4) Stochastic Gradient Descent (L1-regularized regression)

Run:
    pip install -r requirements.txt
    python regression.py --data california_housing.csv

The CSV must contain a median-house-value target column. The script tries
common spellings automatically; use --target if your column has another name.
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDRegressor


RANDOM_STATE = 42
ALPHAS = [0.0, 0.001, 0.01, 0.1, 1.0]
LEARNING_RATES = [0.001, 0.01, 0.05]
MAX_EPOCHS = 1000
TOLERANCE = 1e-7


def normalize_name(name):
    """Make column-name matching independent of spaces and capitalization."""
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def find_target_column(columns, requested=None):
    """Find the target column, or raise a helpful error."""
    if requested:
        wanted = normalize_name(requested)
        for col in columns:
            if normalize_name(col) == wanted:
                return col
        raise ValueError(
            f"Target column '{requested}' was not found. Available columns: "
            f"{list(columns)}"
        )

    candidates = {
        "medianhousevalue",
        "medianhouseprice",
        "medianvalue",
        "housevalue",
        "target",
    }
    for col in columns:
        if normalize_name(col) in candidates:
            return col

    raise ValueError(
        "Could not identify the target column. It should represent median "
        "house value. Re-run with --target 'exact column name'. "
        f"Available columns: {list(columns)}"
    )


def load_and_prepare_data(csv_path, target_arg=None):
    """Load the CSV, keep numeric predictors, and impute missing values."""
    df = pd.read_csv(csv_path)
    target_col = find_target_column(df.columns, target_arg)

    y = pd.to_numeric(df[target_col], errors="coerce")
    X = df.drop(columns=[target_col]).copy()

    # The assignment describes numeric features. Ignore non-numeric columns
    # rather than accidentally turning category names into arbitrary numbers.
    X = X.select_dtypes(include=[np.number]).copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    valid_rows = y.notna()
    X = X.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].reset_index(drop=True)

    if X.shape[1] == 0:
        raise ValueError("No numeric feature columns were found in the CSV.")

    # Median imputation is fitted later on training data only.
    return X, y.to_numpy(dtype=float), target_col


def split_data(X, y):
    """
    Split once into 70% train, 15% validation, 15% test.
    First reserve 30%; then divide that half-and-half.
    """
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def add_intercept(X):
    """Add a column of ones for the bias/intercept parameter."""
    return np.column_stack([np.ones(X.shape[0]), X])


def mse_objective(X, y, weights, alpha=0.0):
    """Mean squared error plus L1 penalty (intercept is not penalized)."""
    errors = X @ weights - y
    return np.mean(errors ** 2) + alpha * np.sum(np.abs(weights[1:]))


def batch_gradient_descent(X, y, max_epochs=MAX_EPOCHS):
    """Batch gradient descent for ordinary (unregularized) linear regression."""
    n, p = X.shape
    weights = np.zeros(p)
    # A safe step size based on the largest eigenvalue of the Hessian.
    lipschitz = 2.0 * (np.linalg.norm(X, ord=2) ** 2) / n
    learning_rate = 1.0 / max(lipschitz, 1e-12)

    for _ in range(max_epochs):
        errors = X @ weights - y
        gradient = (2.0 / n) * (X.T @ errors)
        new_weights = weights - learning_rate * gradient
        if np.linalg.norm(new_weights - weights) < TOLERANCE:
            weights = new_weights
            break
        weights = new_weights
    return weights


def batch_l1_proximal_gradient(X, y, alpha, max_epochs=MAX_EPOCHS):
    """
    Batch proximal-gradient descent for:
        mean((Xw-y)^2) + alpha * sum(abs(w_j)), j excludes intercept.
    The soft-thresholding step performs the L1 shrinkage.
    """
    n, p = X.shape
    weights = np.zeros(p)
    lipschitz = 2.0 * (np.linalg.norm(X, ord=2) ** 2) / n
    step = 1.0 / max(lipschitz, 1e-12)

    for _ in range(max_epochs):
        errors = X @ weights - y
        gradient = (2.0 / n) * (X.T @ errors)
        candidate = weights - step * gradient

        # Soft threshold every feature coefficient, but not the intercept.
        threshold = alpha * step
        candidate[1:] = np.sign(candidate[1:]) * np.maximum(
            np.abs(candidate[1:]) - threshold, 0.0
        )

        if np.linalg.norm(candidate - weights) < TOLERANCE:
            weights = candidate
            break
        weights = candidate
    return weights



def stochastic_gradient_descent(
    X, y, alpha=0.0, learning_rate=0.01,
    max_epochs=MAX_EPOCHS, seed=RANDOM_STATE
):
    penalty = None if alpha == 0.0 else "l1"

    # Match the scaling of our batch L1 objective.
    sklearn_alpha = 0.0 if alpha == 0.0 else alpha / 2.0

    model = SGDRegressor(
        loss="squared_error",
        penalty=penalty,
        alpha=sklearn_alpha,
        fit_intercept=True,
        learning_rate="constant",
        eta0=learning_rate,
        max_iter=max_epochs,
        tol=1e-4,
        shuffle=True,
        random_state=seed,
        early_stopping=False
    )

    # Remove manually added intercept column.
    model.fit(X[:, 1:], y)

    # Return weights in the same format as Batch GD.
    return np.concatenate(([model.intercept_[0]], model.coef_))


def predict(X, weights):
    return X @ weights


def evaluate(y_true, y_pred):
    return {
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def main():
    parser = argparse.ArgumentParser(description="California housing regression lab")
    parser.add_argument("--data", default="california_housing.csv",
                        help="Path to the provided California housing CSV")
    parser.add_argument("--target", default=None,
                        help="Optional exact target-column name")
    parser.add_argument("--output", default="regression_results",
                        help="Folder for metrics, predictions and plots")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    X_df, y, target_col = load_and_prepare_data(args.data, args.target)
    X_train_df, X_val_df, X_test_df, y_train, y_val, y_test = split_data(X_df, y)

    # Fit imputation and scaling on TRAIN only to avoid data leakage.
    imputer = SimpleImputer(strategy="median")
    scaler_X = StandardScaler()
    X_train = imputer.fit_transform(X_train_df)
    X_val = imputer.transform(X_val_df)
    X_test = imputer.transform(X_test_df)

    X_train = scaler_X.fit_transform(X_train)
    X_val = scaler_X.transform(X_val)
    X_test = scaler_X.transform(X_test)

    # Scaling the target makes gradient-descent learning rates more stable.
    # Predictions are converted back to dollars before reporting metrics.
    y_mean = float(np.mean(y_train))
    y_std = float(np.std(y_train))
    if y_std == 0:
        raise ValueError("The target has zero variance; regression is not possible.")
    y_train_scaled = (y_train - y_mean) / y_std
    y_val_scaled = (y_val - y_mean) / y_std

    A_train = add_intercept(X_train)
    A_val = add_intercept(X_val)
    A_test = add_intercept(X_test)

    results = []
    fitted = {}

    # 1. Ordinary linear regression with batch gradient descent.
    w_batch = batch_gradient_descent(A_train, y_train_scaled)
    fitted["Batch GD - Linear"] = w_batch

    # 2. Ordinary linear regression with SGD: choose learning rate by validation MSE.
    best = None
    for lr in LEARNING_RATES:
        w = stochastic_gradient_descent(
            A_train, y_train_scaled, alpha=0.0, learning_rate=lr
        )
        val_mse = mean_squared_error(y_val_scaled, predict(A_val, w))
        if best is None or val_mse < best[0]:
            best = (val_mse, lr, w)
    _, chosen_lr_linear, w_sgd = best
    fitted["SGD - Linear"] = w_sgd

    # 3. L1 regression with batch proximal-gradient descent: tune alpha on validation.
    best = None
    for alpha in ALPHAS[1:]:
        w = batch_l1_proximal_gradient(A_train, y_train_scaled, alpha)
        val_mse = mean_squared_error(y_val_scaled, predict(A_val, w))
        if best is None or val_mse < best[0]:
            best = (val_mse, alpha, w)
    _, chosen_alpha_batch, w_batch_l1 = best
    fitted["Batch GD - L1"] = w_batch_l1

    # 4. L1 regression with SGD: tune alpha and learning rate on validation.
    best = None
    for alpha in ALPHAS[1:]:
        for lr in LEARNING_RATES:
            w = stochastic_gradient_descent(
                A_train, y_train_scaled, alpha=alpha, learning_rate=lr
            )
            val_mse = mean_squared_error(y_val_scaled, predict(A_val, w))
            if best is None or val_mse < best[0]:
                best = (val_mse, alpha, lr, w)
    _, chosen_alpha_sgd, chosen_lr_l1, w_sgd_l1 = best
    fitted["SGD - L1"] = w_sgd_l1

    # Evaluate all four variants on validation and test sets.
    for model_name, weights in fitted.items():
        val_pred_scaled = predict(A_val, weights)
        test_pred_scaled = predict(A_test, weights)
        val_pred = val_pred_scaled * y_std + y_mean
        test_pred = test_pred_scaled * y_std + y_mean

        row = {"Model": model_name}
        row.update({f"Validation {k}": v for k, v in evaluate(y_val, val_pred).items()})
        row.update({f"Test {k}": v for k, v in evaluate(y_test, test_pred).items()})
        results.append(row)

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "model_comparison.csv", index=False)

    # Save one sample inference per model.
    sample = A_test[0:1]
    inference = {
        "actual_median_house_value": float(y_test[0]),
        "predictions": {}
    }
    for model_name, weights in fitted.items():
        scaled_prediction = float(predict(sample, weights)[0])
        inference["predictions"][model_name] = scaled_prediction * y_std + y_mean

    with open(output_dir / "sample_inference.json", "w", encoding="utf-8") as f:
        json.dump(inference, f, indent=4)

    # Save the selected hyperparameters for transparency/reproducibility.
    settings = {
        "random_state": RANDOM_STATE,
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "target_column": str(target_col),
        "numeric_features": list(X_train_df.columns),
        "selected_sgd_learning_rate_linear": chosen_lr_linear,
        "selected_alpha_batch_l1": chosen_alpha_batch,
        "selected_alpha_sgd_l1": chosen_alpha_sgd,
        "selected_learning_rate_sgd_l1": chosen_lr_l1,
        "epochs": MAX_EPOCHS,
        "l1_objective": "mean((y_hat-y)^2) + alpha * sum(abs(feature_weights))",
    }
    with open(output_dir / "experiment_settings.json", "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=4)

    # Plot test-set actual values against predictions for the best test-MSE model.
    best_name = min(
        fitted,
        key=lambda name: next(r["Test MSE"] for r in results if r["Model"] == name)
    )
    best_weights = fitted[best_name]
    best_pred = predict(A_test, best_weights) * y_std + y_mean

    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, best_pred, alpha=0.45)
    low = min(float(np.min(y_test)), float(np.min(best_pred)))
    high = max(float(np.max(y_test)), float(np.max(best_pred)))
    plt.plot([low, high], [low, high], linestyle="--")
    plt.xlabel("Actual median house value ($)")
    plt.ylabel("Predicted median house value ($)")
    plt.title(f"Actual vs Predicted - {best_name}")
    plt.tight_layout()
    plt.savefig(output_dir / "best_model_actual_vs_predicted.png", dpi=150)
    plt.close()

    print("\nDataset and split")
    print("-----------------")
    print(f"Target column: {target_col}")
    print(f"Numeric features: {X_train_df.shape[1]}")
    print(f"Train: {len(y_train)} ({len(y_train)/len(y):.1%})")
    print(f"Validation: {len(y_val)} ({len(y_val)/len(y):.1%})")
    print(f"Test: {len(y_test)} ({len(y_test)/len(y):.1%})")

    print("\nModel comparison (values are in original target units)")
    print("------------------------------------------------------")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    print("\nChosen settings")
    print("---------------")
    print(json.dumps(settings, indent=2))
    print(f"\nBest test-MSE model: {best_name}")
    print(f"Files saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
