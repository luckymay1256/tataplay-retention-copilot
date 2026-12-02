
import pandas as pd
import joblib

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

# Load tuned models
forest_search = joblib.load(
    OUTPUT_DIR / "random_forest_grid_search.joblib"
)

logistic_search = joblib.load(
    OUTPUT_DIR / "logistic_grid_search.joblib"
)

# -----------------------------
# 1. RANDOM FOREST IMPORTANCE
# -----------------------------

forest_model = forest_search.best_estimator_

feature_names = forest_model.named_steps[
    "preprocessor"
].get_feature_names_out()

importances = forest_model.named_steps[
    "classifier"
].feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print("TOP 5 RANDOM FOREST FEATURES")

print(
    importance_df.head(5).to_string(index=False)
)

importance_df.to_csv(
    OUTPUT_DIR / "random_forest_feature_importance.csv",
    index=False
)

# -----------------------------
# 2. LOGISTIC REGRESSION COEFFICIENTS
# -----------------------------

logistic_model = logistic_search.best_estimator_

logistic_feature_names = logistic_model.named_steps[
    "preprocessor"
].get_feature_names_out()

coefficients = logistic_model.named_steps[
    "classifier"
].coef_[0]

coefficient_df = pd.DataFrame({
    "feature": logistic_feature_names,
    "coefficient": coefficients
})

coefficient_df = coefficient_df.sort_values(
    by="coefficient",
    ascending=False
)

print("\nTOP POSITIVE LOGISTIC REGRESSION COEFFICIENTS")

print(
    coefficient_df.head(10).to_string(index=False)
)

print("\nTOP NEGATIVE LOGISTIC REGRESSION COEFFICIENTS")

print(
    coefficient_df.tail(10).to_string(index=False)
)

coefficient_df.to_csv(
    OUTPUT_DIR / "logistic_regression_coefficients.csv",
    index=False
)

print("\nMODEL INTERPRETATION COMPLETED")
