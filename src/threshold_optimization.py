
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

BASE_DIR = Path(__file__).resolve().parent.parent
SPLIT_DIR = BASE_DIR / "data" / "clean" / "churn_splits"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load validation and test datasets
X_val = pd.read_csv(SPLIT_DIR / "X_val.csv")
y_val = pd.read_csv(SPLIT_DIR / "y_val.csv").squeeze()

X_test = pd.read_csv(SPLIT_DIR / "X_test.csv")
y_test = pd.read_csv(SPLIT_DIR / "y_test.csv").squeeze()

# Load tuned models
logistic_search = joblib.load(
    OUTPUT_DIR / "logistic_grid_search.joblib"
)

forest_search = joblib.load(
    OUTPUT_DIR / "random_forest_grid_search.joblib"
)

models = {
    "Logistic Regression": logistic_search.best_estimator_,
    "Random Forest": forest_search.best_estimator_
}

# Business costs
MISSED_CHURN_COST = 1200
NEEDLESS_OFFER_COST = 300

thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)

results = []
selected_models = {}

print("VALIDATION THRESHOLD OPTIMIZATION")


def calculate_cost(actual, predicted):

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    cost = (
        fn * MISSED_CHURN_COST
        + fp * NEEDLESS_OFFER_COST
    )

    return cost, tn, fp, fn, tp


# Search thresholds using validation data only
for model_name, model in models.items():

    probabilities = model.predict_proba(X_val)[:, 1]

    best_cost = float("inf")
    best_threshold = None

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        cost, tn, fp, fn, tp = calculate_cost(
            y_val,
            predictions
        )

        results.append({
            "model": model_name,
            "threshold": threshold,
            "cost_inr": cost,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_val, predictions, zero_division=0
            )
        })

        if cost < best_cost:
            best_cost = cost
            best_threshold = threshold

    selected_models[model_name] = {
        "model": model,
        "threshold": best_threshold,
        "validation_cost": best_cost
    }

# Display all threshold results
results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "threshold_search_results.csv",
    index=False
)

print("\nBEST VALIDATION THRESHOLD")

for model_name, details in selected_models.items():

    print(f"\n{model_name}")
    print("Best threshold:", details["threshold"])
    print("Minimum validation cost: INR", details["validation_cost"])

# Select model using validation cost only
selected_name = min(
    selected_models,
    key=lambda name: selected_models[name]["validation_cost"]
)

selected = selected_models[selected_name]

print("\nSELECTED MODEL:", selected_name)
print("Selected threshold:", selected["threshold"])
print("Validation cost: INR", selected["validation_cost"])

# Evaluate both models on test data only after threshold selection
print("\nFINAL TEST EVALUATION")

test_results = []

for model_name, details in selected_models.items():

    model = details["model"]
    threshold = details["threshold"]

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    cost, tn, fp, fn, tp = calculate_cost(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    test_results.append({
        "model": model_name,
        "threshold": threshold,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "test_cost_inr": cost
    })

    print(f"\n{model_name}")
    print("Threshold:", threshold)
    print("TN:", tn, "| FP:", fp, "| FN:", fn, "| TP:", tp)
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))
    print("Test business cost: INR", cost)

test_results_df = pd.DataFrame(test_results)

test_results_df.to_csv(
    OUTPUT_DIR / "test_model_comparison.csv",
    index=False
)

# Business policy comparisons
number_of_churners = int(y_test.sum())
number_of_non_churners = int((y_test == 0).sum())

no_action_cost = number_of_churners * MISSED_CHURN_COST
everyone_offer_cost = number_of_non_churners * NEEDLESS_OFFER_COST

print("\nBUSINESS POLICY COMPARISON")
print("No action cost: INR", no_action_cost)
print("Offer everyone cost: INR", everyone_offer_cost)

print("\nTHRESHOLD OPTIMIZATION COMPLETED")
