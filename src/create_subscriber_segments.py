
import pandas as pd
import joblib

from pathlib import Path
from sklearn.cluster import KMeans

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

# --------------------------------------------------
# 1. Load scaled and original subscriber data
# --------------------------------------------------

scaled_data = pd.read_csv(
    DATA_DIR / "segmentation_scaled.csv"
)

subscribers = pd.read_csv(
    DATA_DIR / "subscribers.csv"
)

features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = scaled_data[features]

# --------------------------------------------------
# 2. Apply final K-Means model (K=3)
# --------------------------------------------------

kmeans = KMeans(
    n_clusters=3,
    n_init=10,
    random_state=42
)

segment_ids = kmeans.fit_predict(X)

# --------------------------------------------------
# 3. Create meaningful business segment names
# --------------------------------------------------

segment_name_mapping = {
    0: "Premium Highly Engaged Subscribers",
    1: "Established Moderate-Usage Subscribers",
    2: "Newer At-Risk Subscribers"
}

# --------------------------------------------------
# 4. Create required segments output
# --------------------------------------------------

segments = pd.DataFrame({
    "subscriber_id": subscribers["subscriber_id"],
    "segment_id": segment_ids
})

segments["segment_name"] = segments["segment_id"].map(
    segment_name_mapping
)

output_path = OUTPUT_DIR / "segments.csv"

segments.to_csv(output_path, index=False)

# --------------------------------------------------
# 5. Save the fitted K-Means model
# --------------------------------------------------

joblib.dump(
    kmeans,
    OUTPUT_DIR / "kmeans_model.joblib"
)

# --------------------------------------------------
# 6. Verify output
# --------------------------------------------------

print("SEGMENT ASSIGNMENT COMPLETED")
print("=" * 50)

print("Total subscribers:", len(segments))
print("\nSegment distribution:")
print(segments["segment_name"].value_counts())

print("\nOutput columns:")
print(list(segments.columns))

print("\nMissing values:")
print(segments.isnull().sum())

print("\nSaved:", output_path)
