
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import StratifiedKFold, GridSearchCV

BASE_DIR = Path(__file__).resolve().parent.parent
SPLIT_DIR = BASE_DIR / "data" / "clean" / "churn_splits"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

X_train = pd.read_csv(SPLIT_DIR / "X_train.csv")
y_train = pd.read_csv(SPLIT_DIR / "y_train.csv").squeeze()

numeric_features = [
    "tenure_months", "age", "add_on_count",
    "monthly_recharge_inr", "hours_watched_per_week",
    "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days"
]

categorical_features = [
    "city", "plan_id", "payment_mode", "auto_renew"
]


def create_pipeline(classifier):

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

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Logistic Regression tuning
logistic_pipeline = create_pipeline(
    LogisticRegression(max_iter=1000)
)

logistic_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

logistic_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=logistic_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    refit=True
)

print("TUNING LOGISTIC REGRESSION...")
logistic_search.fit(X_train, y_train)

# Random Forest tuning
forest_pipeline = create_pipeline(
    RandomForestClassifier(random_state=42)
)

forest_grid = {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5]
}

forest_search = GridSearchCV(
    estimator=forest_pipeline,
    param_grid=forest_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    refit=True
)

print("\nTUNING RANDOM FOREST...")
forest_search.fit(X_train, y_train)

# Display results
print("\nLOGISTIC REGRESSION RESULTS")
print("Best parameters:", logistic_search.best_params_)
print("Best mean CV F1:", round(logistic_search.best_score_, 4))

logistic_std = logistic_search.cv_results_["std_test_score"][
    logistic_search.best_index_
]
print("CV F1 standard deviation:", round(logistic_std, 4))

print("\nRANDOM FOREST RESULTS")
print("Best parameters:", forest_search.best_params_)
print("Best mean CV F1:", round(forest_search.best_score_, 4))

forest_std = forest_search.cv_results_["std_test_score"][
    forest_search.best_index_
]
print("CV F1 standard deviation:", round(forest_std, 4))

print("\nGRID SEARCH VERIFICATION")
print("Logistic combinations:", len(logistic_search.cv_results_["params"]))
print("Random Forest combinations:", len(forest_search.cv_results_["params"]))
print("Random Forest model fits:", len(forest_search.cv_results_["params"]) * 5)

# Save fitted searches for the next stage
import joblib

joblib.dump(
    logistic_search,
    OUTPUT_DIR / "logistic_grid_search.joblib"
)

joblib.dump(
    forest_search,
    OUTPUT_DIR / "random_forest_grid_search.joblib"
)

print("\nTUNED MODELS SAVED SUCCESSFULLY")
