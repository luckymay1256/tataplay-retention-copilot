
import pandas as pd

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

# --------------------------------------------------
# 1. Load clean subscriber data
# --------------------------------------------------

data = pd.read_csv(
    DATA_DIR / "subscribers.csv"
)

# --------------------------------------------------
# 2. Select viewing-related variables
# --------------------------------------------------

features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

viewing_data = data[features]

# --------------------------------------------------
# 3. Calculate correlation matrix
# --------------------------------------------------

correlation_matrix = viewing_data.corr()

print("VIEWING FEATURE CORRELATION MATRIX")
print("=" * 65)
print(correlation_matrix.round(3).to_string())

# --------------------------------------------------
# 4. Identify pairs with absolute correlation > 0.9
# --------------------------------------------------

print("\nHIGHLY CORRELATED FEATURE PAIRS")
print("=" * 65)

high_correlations = []

for i in range(len(features)):
    for j in range(i + 1, len(features)):

        feature_1 = features[i]
        feature_2 = features[j]

        correlation = correlation_matrix.loc[
            feature_1, feature_2
        ]

        if abs(correlation) > 0.9:
            high_correlations.append({
                "Feature 1": feature_1,
                "Feature 2": feature_2,
                "Correlation": correlation
            })

if high_correlations:
    high_corr_df = pd.DataFrame(high_correlations)

    print(high_corr_df.round(3).to_string(index=False))
else:
    print("No feature pairs have absolute correlation above 0.9.")

# --------------------------------------------------
# 5. Save correlation matrix
# --------------------------------------------------

output_path = OUTPUT_DIR / "correlation_matrix.csv"

correlation_matrix.to_csv(output_path)

print("\nSaved:", output_path)

print("\nTOTAL HIGHLY CORRELATED PAIRS:", len(high_correlations))
