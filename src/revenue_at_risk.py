
import pandas as pd
import joblib

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

# --------------------------------------------------
# 1. Load Part B test predictions
# --------------------------------------------------

test_scores = pd.read_csv(OUTPUT_DIR / "test_scores.csv")

print("PART B TEST SUBSCRIBERS:", len(test_scores))

# --------------------------------------------------
# 2. Load original subscriber data
# --------------------------------------------------

subscribers = pd.read_csv(DATA_DIR / "subscribers.csv")

# Load segment assignments for all subscribers
segments = pd.read_csv(OUTPUT_DIR / "segments.csv")

# Merge actual labels and segment names
subscriber_info = subscribers[
    ["subscriber_id", "churned"]
].rename(
    columns={"churned": "actual_churned"}
).merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left"
)

# Merge with Part B test predictions
results = test_scores.merge(
    subscriber_info,
    on="subscriber_id",
    how="left"
)
# Use the actual churn label, not the model's predicted class
results["churned"] = results["actual_churned"]

# --------------------------------------------------
# 3. Load tuned Ridge model
# --------------------------------------------------

ridge_model = joblib.load(
    OUTPUT_DIR / "ridge_regression.joblib"
)

# Required seven features
features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

# --------------------------------------------------
# 4. Prepare features for all 480 test subscribers
# --------------------------------------------------

test_subscribers = results[
    ["subscriber_id"]
].merge(
    subscribers,
    on="subscriber_id",
    how="left"
)

# Predict next-cycle recharge for everyone,
# including subscribers who have churned
predicted_recharge = ridge_model.predict(
    test_subscribers[features]
)

results["predicted_next_recharge_inr"] = predicted_recharge

# --------------------------------------------------
# 5. Calculate revenue at risk
# --------------------------------------------------

results["revenue_at_risk_inr"] = (
    results["churn_probability"]
    * results["predicted_next_recharge_inr"]
)

# --------------------------------------------------
# 6. Select and rank top 15 subscribers
# --------------------------------------------------

results = results.sort_values(
    by="revenue_at_risk_inr",
    ascending=False
).head(15).copy()

results = results.rename(columns={
    "predicted_next_recharge_inr": "predicted_next_recharge_inr"
})

results["priority_rank"] = range(1, len(results) + 1)

# Keep exactly the six required columns
priority_list = results[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
].copy()

# --------------------------------------------------
# 7. Save required output
# --------------------------------------------------

output_path = OUTPUT_DIR / "retention_priority.csv"

priority_list.to_csv(output_path, index=False)

# --------------------------------------------------
# 8. Verify acceptance criteria
# --------------------------------------------------

actual_churners = int(priority_list["churned"].sum())

total_revenue_at_risk = priority_list[
    "revenue_at_risk_inr"
].sum()

print("\nTOP 15 SUBSCRIBERS BY REVENUE AT RISK")
print("=" * 110)
print(priority_list.round(2).to_string(index=False))

print("\nTOTAL REVENUE AT RISK:")
print(f"INR {total_revenue_at_risk:,.2f}")

print("\nNUMBER OF ACTUAL CHURNERS IN TOP 15:")
print(actual_churners)

print("\nREQUIRED MINIMUM: 9 ACTUAL CHURNERS")

if actual_churners >= 9:
    print("ACCEPTANCE CHECK: PASSED")
else:
    print("ACCEPTANCE CHECK: NOT MET")

print("\nOUTPUT FILE:", output_path)
print("OUTPUT ROWS:", len(priority_list))
print("OUTPUT COLUMNS:", list(priority_list.columns))
