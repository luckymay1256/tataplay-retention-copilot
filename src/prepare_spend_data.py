
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Load subscriber dataset
df = pd.read_csv(
    BASE_DIR / "data" / "clean" / "subscribers.csv"
)

# Select prediction target
target = "next_cycle_recharge_inr"

# Select predictor features
features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

print("SPENDING PREDICTION DATA INSPECTION")
print("=" * 55)

print("\nDataset shape:", df.shape)

print("\nTarget:", target)
print("Target missing values:", df[target].isnull().sum())

print("\nSelected features:")
print(features)

print("\nFeature missing values:")
print(df[features].isnull().sum())

# Remove rows where target is missing
model_data = df.dropna(subset=[target]).copy()

print("\nRows available for regression:", len(model_data))
print("Rows excluded due to missing target:", len(df) - len(model_data))

print("\nTARGET SUMMARY:")
print(model_data[target].describe().round(2))

print("\nSPENDING DATA INSPECTION COMPLETED")
