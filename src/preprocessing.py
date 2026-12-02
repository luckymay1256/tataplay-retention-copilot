
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
SPLIT_DIR = BASE_DIR / "data" / "clean" / "churn_splits"

X_train = pd.read_csv(SPLIT_DIR / "X_train.csv")
X_val = pd.read_csv(SPLIT_DIR / "X_val.csv")

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# Fit only on training data
X_train_transformed = preprocessor.fit_transform(X_train)

# Validation data is transformed without fitting again
X_val_transformed = preprocessor.transform(X_val)

feature_names = preprocessor.get_feature_names_out()

print("PREPROCESSING PIPELINE VERIFICATION")

print("\nOriginal training shape:", X_train.shape)
print("Transformed training shape:", X_train_transformed.shape)

print("\nOriginal validation shape:", X_val.shape)
print("Transformed validation shape:", X_val_transformed.shape)

print("\nOutput feature count:", len(feature_names))

print("\nFirst 10 transformed feature names:")
for name in feature_names[:10]:
    print(name)

# Check for missing values after transformation
if hasattr(X_train_transformed, "data") and not isinstance(
    X_train_transformed, np.ndarray
):
    missing_after = np.isnan(X_train_transformed.data).any()
else:
    missing_after = np.isnan(X_train_transformed).any()

print("\nMissing values after preprocessing:", missing_after)

# Check median age and scaling statistics
numeric_imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]

age_position = numeric_features.index("age")
tenure_position = numeric_features.index("tenure_months")

print("\nMedian age used:", numeric_imputer.statistics_[age_position])
print("Training mean tenure:", scaler.mean_[tenure_position])

# Compare with full dataset mean for leakage explanation
full_data = pd.read_csv(
    BASE_DIR / "data" / "clean" / "churn_modeling_table.csv"
)

print(
    "Full dataset mean tenure:",
    round(full_data["tenure_months"].mean(), 2)
)

print("\nPREPROCESSING COMPLETED")
