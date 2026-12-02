
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

BASE_DIR = Path(__file__).resolve().parent.parent
SPLIT_DIR = BASE_DIR / "data" / "clean" / "churn_splits"

X_train = pd.read_csv(SPLIT_DIR / "X_train.csv")
X_val = pd.read_csv(SPLIT_DIR / "X_val.csv")

y_train = pd.read_csv(SPLIT_DIR / "y_train.csv").squeeze()
y_val = pd.read_csv(SPLIT_DIR / "y_val.csv").squeeze()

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


def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])


def create_pipeline(classifier):

    return Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", classifier)
    ])


print("BASELINE MODEL EVALUATION")

# 1. Majority-class baseline
majority_predictions = [0] * len(y_val)

print("\n1. MAJORITY CLASS BASELINE")
print("Validation Accuracy:", round(
    accuracy_score(y_val, majority_predictions), 4
))
print("Validation Churn F1:", round(
    f1_score(y_val, majority_predictions), 4
))

# 2. Logistic Regression
logistic_model = create_pipeline(
    LogisticRegression(max_iter=1000)
)

logistic_model.fit(X_train, y_train)
logistic_predictions = logistic_model.predict(X_val)

print("\n2. LOGISTIC REGRESSION")
print("Validation Accuracy:", round(
    accuracy_score(y_val, logistic_predictions), 4
))
print("Precision:", round(
    precision_score(y_val, logistic_predictions), 4
))
print("Recall:", round(
    recall_score(y_val, logistic_predictions), 4
))
print("Churn F1:", round(
    f1_score(y_val, logistic_predictions), 4
))

# 3. Unrestricted Decision Tree
tree_model = create_pipeline(
    DecisionTreeClassifier(random_state=42)
)

tree_model.fit(X_train, y_train)

tree_train_predictions = tree_model.predict(X_train)
tree_val_predictions = tree_model.predict(X_val)

print("\n3. UNRESTRICTED DECISION TREE")
print("Training Accuracy:", round(
    accuracy_score(y_train, tree_train_predictions), 4
))
print("Validation Accuracy:", round(
    accuracy_score(y_val, tree_val_predictions), 4
))
print("Validation Churn F1:", round(
    f1_score(y_val, tree_val_predictions), 4
))

# 4. Unrestricted Random Forest
forest_model = create_pipeline(
    RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
)

forest_model.fit(X_train, y_train)

forest_train_predictions = forest_model.predict(X_train)
forest_val_predictions = forest_model.predict(X_val)

print("\n4. UNRESTRICTED RANDOM FOREST")
print("Training Accuracy:", round(
    accuracy_score(y_train, forest_train_predictions), 4
))
print("Validation Accuracy:", round(
    accuracy_score(y_val, forest_val_predictions), 4
))
print("Validation Churn F1:", round(
    f1_score(y_val, forest_val_predictions), 4
))

# 5. Decision Tree depth experiment
depth_results = []

for depth in range(1, 11):

    model = create_pipeline(
        DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        )
    )

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)

    depth_results.append({
        "max_depth": depth,
        "training_accuracy": accuracy_score(
            y_train, train_predictions
        ),
        "validation_churn_f1": f1_score(
            y_val, val_predictions
        )
    })

depth_df = pd.DataFrame(depth_results)

print("\n5. DECISION TREE DEPTH EXPERIMENT")
print(depth_df.round(4).to_string(index=False))

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

depth_df.to_csv(
    OUTPUT_DIR / "decision_tree_depth_results.csv",
    index=False
)

print("\nDepth experiment saved to outputs/decision_tree_depth_results.csv")
print("\nBASELINE EVALUATION COMPLETED")
