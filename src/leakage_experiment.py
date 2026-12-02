
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = Path(__file__).resolve().parent.parent
SPLIT_DIR = BASE_DIR / "data" / "clean" / "churn_splits"

train = pd.read_csv(SPLIT_DIR / "train_full.csv")
val = pd.read_csv(SPLIT_DIR / "validation_full.csv")

target = "churned"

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

leakage_numeric = numeric_features + [
    "next_cycle_recharge_inr"
]

leakage_categorical = categorical_features + [
    "closure_request_logged"
]


def evaluate_model(numeric_cols, categorical_cols, label):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    X_train = train[numeric_cols + categorical_cols]
    y_train = train[target]

    X_val = val[numeric_cols + categorical_cols]
    y_val = val[target]

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    f1 = f1_score(y_val, predictions)

    print(f"\n{label}")
    print("Validation Accuracy:", round(accuracy, 4))
    print("Validation F1:", round(f1, 4))

    return accuracy, f1


print("DATA LEAKAGE EXPERIMENT")

with_leakage = evaluate_model(
    leakage_numeric,
    leakage_categorical,
    "MODEL WITH LEAKAGE"
)

without_leakage = evaluate_model(
    numeric_features,
    categorical_features,
    "MODEL WITHOUT LEAKAGE"
)

print("\nCOMPARISON")
print("With leakage    - Accuracy:", round(with_leakage[0], 4),
      "| F1:", round(with_leakage[1], 4))

print("Without leakage - Accuracy:", round(without_leakage[0], 4),
      "| F1:", round(without_leakage[1], 4))
