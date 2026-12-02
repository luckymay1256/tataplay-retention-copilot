
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
SPLIT_DIR = BASE_DIR / "data" / "clean" / "churn_splits"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load the saved splits
X_train = pd.read_csv(SPLIT_DIR / "X_train.csv")
X_val = pd.read_csv(SPLIT_DIR / "X_val.csv")
X_test = pd.read_csv(SPLIT_DIR / "X_test.csv")

y_train = pd.read_csv(SPLIT_DIR / "y_train.csv").squeeze()
y_val = pd.read_csv(SPLIT_DIR / "y_val.csv").squeeze()
y_test = pd.read_csv(SPLIT_DIR / "y_test.csv").squeeze()

# Identify numerical and categorical columns
numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "str"]
).columns.tolist()

print("Numerical features:", numeric_features)
print("Categorical features:", categorical_features)

# Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Define models and parameter grids
models = {
    "Logistic Regression": (
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),
        {
            "classifier__C": [0.1, 1, 10]
        }
    ),

    "Random Forest": (
        RandomForestClassifier(
            class_weight="balanced",
            random_state=42
        ),
        {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [None, 10, 20],
            "classifier__min_samples_leaf": [1, 3]
        }
    ),

    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=42),
        {
            "classifier__n_estimators": [100, 200],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_depth": [2, 3]
        }
    )
}

results = []

# Train and tune each model using training data only
for name, (model, param_grid) in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    grid = GridSearchCV(
        pipeline,
        param_grid,
        cv=3,
        scoring="roc_auc",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    # Evaluate on validation data
    val_probabilities = grid.best_estimator_.predict_proba(X_val)[:, 1]
    val_predictions = (val_probabilities >= 0.5).astype(int)

    result = {
        "model": name,
        "best_cv_auc": grid.best_score_,
        "validation_accuracy": accuracy_score(y_val, val_predictions),
        "validation_precision": precision_score(
            y_val, val_predictions, zero_division=0
        ),
        "validation_recall": recall_score(
            y_val, val_predictions, zero_division=0
        ),
        "validation_f1": f1_score(
            y_val, val_predictions, zero_division=0
        ),
        "validation_roc_auc": roc_auc_score(
            y_val, val_probabilities
        ),
        "best_parameters": str(grid.best_params_)
    }

    results.append(result)

    print("Best parameters:", grid.best_params_)
    print("Validation ROC-AUC:", round(result["validation_roc_auc"], 4))

# Save comparison results
results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_DIR / "churn_model_comparison.csv", index=False)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

print("\nSaved comparison to outputs/churn_model_comparison.csv")
