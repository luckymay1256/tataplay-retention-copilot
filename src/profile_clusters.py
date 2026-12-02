
import pandas as pd

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

# --------------------------------------------------
# 1. Load subscriber data and segment assignments
# --------------------------------------------------

subscribers = pd.read_csv(
    DATA_DIR / "subscribers.csv"
)

segments = pd.read_csv(
    OUTPUT_DIR / "segments.csv"
)

data = subscribers.merge(
    segments,
    on="subscriber_id",
    how="inner"
)

# --------------------------------------------------
# 2. Calculate segment profiles
# --------------------------------------------------

profiles = data.groupby(
    ["segment_id", "segment_name"]
).agg(
    subscriber_count=("subscriber_id", "count"),
    mean_tenure_months=("tenure_months", "mean"),
    mean_hours_watched_per_week=("hours_watched_per_week", "mean"),
    mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

profiles["subscriber_percentage"] = (
    profiles["subscriber_count"] / len(data) * 100
)

# --------------------------------------------------
# 3. Identify Premium and At-Risk segments
# --------------------------------------------------

premium_segment = profiles.loc[
    profiles["mean_monthly_recharge_inr"].idxmax()
]

at_risk_segment = profiles.loc[
    profiles["churn_rate"].idxmax()
]

print("SEGMENT PROFILES")
print("=" * 100)

print(
    profiles.round(3).to_string(index=False)
)

print("\nBUSINESS IDENTIFICATION")
print("=" * 60)

print(
    "PREMIUM SEGMENT:",
    premium_segment["segment_name"]
)

print(
    "Highest mean monthly recharge:",
    f"INR {premium_segment['mean_monthly_recharge_inr']:.2f}"
)

print(
    "\nAT-RISK SEGMENT:",
    at_risk_segment["segment_name"]
)

print(
    "Highest churn rate:",
    f"{at_risk_segment['churn_rate'] * 100:.2f}%"
)

# --------------------------------------------------
# 4. Recommended business actions
# --------------------------------------------------

print("\nRECOMMENDED BUSINESS ACTIONS")
print("=" * 60)

print(
    "Premium Highly Engaged Subscribers: "
    "Offer loyalty rewards, premium add-ons and renewal benefits."
)

print(
    "Established Moderate-Usage Subscribers: "
    "Encourage engagement through personalised content "
    "and suitable plan recommendations."
)

print(
    "Newer At-Risk Subscribers: "
    "Prioritise retention offers, onboarding support "
    "and proactive customer service."
)

# --------------------------------------------------
# 5. Save segment profiles
# --------------------------------------------------

output_path = OUTPUT_DIR / "cluster_profiles.csv"

profiles.to_csv(output_path, index=False)

print("\nSaved:", output_path)
print("Total subscribers profiled:", profiles["subscriber_count"].sum())
