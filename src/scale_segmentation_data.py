
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent

# Load subscriber data
df = pd.read_csv(
    BASE_DIR / "data" / "clean" / "subscribers.csv"
)

# Select segmentation features
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features]

# Standardise features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Convert scaled data into DataFrame
scaled_df = pd.DataFrame(
    X_scaled,
    columns=features
)

# Save scaled dataset
output_path = (
    BASE_DIR / "data" / "clean" / "segmentation_scaled.csv"
)

scaled_df.to_csv(output_path, index=False)

# Save scaler for future new-subscriber predictions
joblib.dump(
    scaler,
    BASE_DIR / "outputs" / "segmentation_scaler.joblib"
)

print("ORIGINAL FEATURE MEANS:")
print(X.mean())

print("\nSCALED FEATURE MEANS:")
print(scaled_df.mean().round(4))

print("\nSCALED FEATURE STANDARD DEVIATIONS:")
print(scaled_df.std(ddof=0).round(4))

print("\nSCALED DATA SHAPE:", scaled_df.shape)
print("\nSCALED DATA SAVED:", output_path)
print("\nSCALER SAVED SUCCESSFULLY")
