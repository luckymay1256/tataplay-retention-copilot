
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

# --------------------------------------------------
# 1. Load clean subscriber data
# --------------------------------------------------

df = pd.read_csv(DATA_DIR / "subscribers.csv")

# Use only subscribers who have not churned
df = df[df["churned"] == 0].copy()

features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

X = df[features]
y = df[target]

print("DATASET SHAPE:", df.shape)
print("FEATURES:", features)
print("TARGET:", target)

# --------------------------------------------------
# 2. Train-test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTRAINING ROWS:", len(X_train))
print("TEST ROWS:", len(X_test))

# --------------------------------------------------
# 3. Linear Regression baseline
# --------------------------------------------------

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_pipeline.fit(X_train, y_train)

linear_predictions = linear_pipeline.predict(X_test)

# --------------------------------------------------
# 4. Ridge Regression with GridSearchCV
# --------------------------------------------------

alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_search = GridSearchCV(
    ridge_pipeline,
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
    n_jobs=-1
)

ridge_search.fit(X_train, y_train)

best_ridge = ridge_search.best_estimator_
ridge_predictions = best_ridge.predict(X_test)

# --------------------------------------------------
# 5. Lasso Regression with GridSearchCV
# --------------------------------------------------

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_search = GridSearchCV(
    lasso_pipeline,
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2",
    n_jobs=-1
)

lasso_search.fit(X_train, y_train)

best_lasso = lasso_search.best_estimator_
lasso_predictions = best_lasso.predict(X_test)

# --------------------------------------------------
# 6. Evaluation function
# --------------------------------------------------

def evaluate_model(name, predictions, cv_r2=None, alpha=None):
    results = {
        "model": name,
        "best_alpha": alpha,
        "cross_validated_r2": cv_r2,
        "test_r2": r2_score(y_test, predictions),
        "test_mae": mean_absolute_error(y_test, predictions),
        "test_rmse": np.sqrt(mean_squared_error(y_test, predictions))
    }

    return results


results = []

results.append(
    evaluate_model(
        "Linear Regression",
        linear_predictions
    )
)

results.append(
    evaluate_model(
        "Ridge Regression",
        ridge_predictions,
        ridge_search.best_score_,
        ridge_search.best_params_["model__alpha"]
    )
)

results.append(
    evaluate_model(
        "Lasso Regression",
        lasso_predictions,
        lasso_search.best_score_,
        lasso_search.best_params_["model__alpha"]
    )
)

comparison = pd.DataFrame(results)

# --------------------------------------------------
# 7. Display results
# --------------------------------------------------

print("\nSPEND MODEL COMPARISON")
print("=" * 100)
print(comparison.round(6).to_string(index=False))

print("\nRIDGE BEST ALPHA:", ridge_search.best_params_["model__alpha"])
print("RIDGE CROSS-VALIDATED R2:", round(ridge_search.best_score_, 6))

print("\nLASSO BEST ALPHA:", lasso_search.best_params_["model__alpha"])
print("LASSO CROSS-VALIDATED R2:", round(lasso_search.best_score_, 6))

# --------------------------------------------------
# 8. Save models and results
# --------------------------------------------------

joblib.dump(linear_pipeline, OUTPUT_DIR / "linear_regression.joblib")
joblib.dump(best_ridge, OUTPUT_DIR / "ridge_regression.joblib")
joblib.dump(best_lasso, OUTPUT_DIR / "lasso_regression.joblib")

comparison.to_csv(
    OUTPUT_DIR / "spend_model_comparison.csv",
    index=False
)

print("\nSAVED:")
print("outputs/linear_regression.joblib")
print("outputs/ridge_regression.joblib")
print("outputs/lasso_regression.joblib")
print("outputs/spend_model_comparison.csv")

print("\nSPEND MODEL TRAINING COMPLETED")

# --------------------------------------------------
# 9. Display Lasso coefficients and removed features
# --------------------------------------------------

lasso_coefficients = best_lasso.named_steps["model"].coef_

coefficient_table = pd.DataFrame({
    "feature": features,
    "coefficient": lasso_coefficients
})

print("\nLASSO COEFFICIENTS")
print("=" * 60)
print(coefficient_table.to_string(index=False))

zero_features = coefficient_table.loc[
    coefficient_table["coefficient"] == 0,
    "feature"
].tolist()

print("\nFEATURES REMOVED BY LASSO:")
print(zero_features)

coefficient_table.to_csv(
    OUTPUT_DIR / "lasso_coefficients.csv",
    index=False
)
