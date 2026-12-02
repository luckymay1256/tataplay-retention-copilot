
import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SPLIT_DIR = BASE_DIR / "data" / "clean" / "churn_splits"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Selected model and threshold
SELECTED_MODEL_NAME = "Random Forest"
SELECTED_THRESHOLD = 0.30

# Load tuned Random Forest
forest_search = joblib.load(
    OUTPUT_DIR / "random_forest_grid_search.joblib"
)

selected_model = forest_search.best_estimator_

# Load test data
X_test = pd.read_csv(SPLIT_DIR / "X_test.csv")
y_test = pd.read_csv(SPLIT_DIR / "y_test.csv").squeeze()

test_ids = pd.read_csv(
    SPLIT_DIR / "test_subscriber_ids.csv"
)["subscriber_id"]

# Generate predictions before saving
original_probabilities = selected_model.predict_proba(
    X_test
)[:, 1]

original_predictions = (
    original_probabilities >= SELECTED_THRESHOLD
).astype(int)

# Save complete pipeline
model_path = OUTPUT_DIR / "churn_model.joblib"

joblib.dump(selected_model, model_path)

# Reload saved model
loaded_model = joblib.load(model_path)

reloaded_probabilities = loaded_model.predict_proba(
    X_test
)[:, 1]

reloaded_predictions = (
    reloaded_probabilities >= SELECTED_THRESHOLD
).astype(int)

# Verify exact reproduction
probabilities_match = np.array_equal(
    original_probabilities,
    reloaded_probabilities
)

predictions_match = np.array_equal(
    original_predictions,
    reloaded_predictions
)

print("MODEL SAVE AND RELOAD VERIFICATION")
print("Probability reproduction:", probabilities_match)
print("Prediction reproduction:", predictions_match)

if not probabilities_match or not predictions_match:
    raise RuntimeError("Saved model predictions do not match!")

# Create required test scores file
test_scores = pd.DataFrame({
    "subscriber_id": test_ids,
    "churn_probability": reloaded_probabilities,
    "churned": reloaded_predictions
})

scores_path = OUTPUT_DIR / "test_scores.csv"

test_scores.to_csv(scores_path, index=False)

# Save selected model metadata
metadata = {
    "selected_model": SELECTED_MODEL_NAME,
    "decision_threshold": SELECTED_THRESHOLD,
    "selection_basis": "Lowest validation business cost",
    "validation_business_cost_inr": 51900,
    "test_business_cost_inr": 54600,
    "test_recall": 0.7184,
    "test_f1": 0.6091,
    "missed_churn_cost_inr": 1200,
    "needless_offer_cost_inr": 300
}

with open(
    OUTPUT_DIR / "churn_model_metadata.json",
    "w"
) as file:
    json.dump(metadata, file, indent=4)

print("\nFINAL MODEL SAVED:", model_path)
print("TEST SCORES SAVED:", scores_path)

print("\nTest score shape:", test_scores.shape)
print("\nFirst five test scores:")
print(test_scores.head().to_string(index=False))

print("\nFINAL MODEL SAVING COMPLETED")
