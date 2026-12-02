
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Load cleaned subscriber data
file_path = BASE_DIR / "data" / "clean" / "subscribers.csv"
df = pd.read_csv(file_path)

print("SUBSCRIBER DATASET SHAPE:", df.shape)

print("\nAVAILABLE COLUMNS:")
print(df.columns.tolist())

print("\nFIRST FIVE ROWS:")
print(df.head().to_string(index=False))

# Check required segmentation features
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

print("\nREQUIRED FEATURE CHECK:")
for feature in features:
    print(feature, "->", feature in df.columns)

print("\nMISSING VALUES:")
print(df[features].isnull().sum())

print("\nSEGMENTATION DATA INSPECTION COMPLETED")
