
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import pairwise_distances

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

# --------------------------------------------------
# 1. Load the fitted scaler and K-Means model
# --------------------------------------------------

scaler = joblib.load(
    OUTPUT_DIR / "segmentation_scaler.joblib"
)

kmeans = joblib.load(
    OUTPUT_DIR / "kmeans_model.joblib"
)

# --------------------------------------------------
# 2. Define the hypothetical new subscriber
# --------------------------------------------------

new_subscriber = pd.DataFrame({
    "tenure_months": [4],
    "hours_watched_per_week": [15],
    "monthly_recharge_inr": [520]
})

features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

print("NEW SUBSCRIBER DETAILS")
print(new_subscriber.to_string(index=False))

# --------------------------------------------------
# 3. Scale the subscriber data
# --------------------------------------------------

scaled_subscriber = scaler.transform(new_subscriber[features])

# --------------------------------------------------
# 4. Calculate Euclidean distance to each centroid
# --------------------------------------------------

distances = pairwise_distances(
    scaled_subscriber,
    kmeans.cluster_centers_,
    metric="euclidean"
)[0]

segment_names = {
    0: "Premium Highly Engaged Subscribers",
    1: "Established Moderate-Usage Subscribers",
    2: "Newer At-Risk Subscribers"
}

print("\nDISTANCE TO EACH CLUSTER CENTROID")
print("=" * 65)

for segment_id, distance in enumerate(distances):
    print(
        f"Segment {segment_id} - "
        f"{segment_names[segment_id]}: "
        f"{distance:.4f}"
    )

# --------------------------------------------------
# 5. Identify the nearest centroid
# --------------------------------------------------

nearest_segment_id = int(distances.argmin())

print("\nNEAREST SEGMENT")
print("=" * 65)

print("Segment ID:", nearest_segment_id)
print("Segment Name:", segment_names[nearest_segment_id])
print("Distance:", round(distances[nearest_segment_id], 4))

# --------------------------------------------------
# 6. Verify using K-Means predict()
# --------------------------------------------------

scaled_subscriber_df = pd.DataFrame(
    scaled_subscriber,
    columns=features
)

predicted_segment_id = int(
    kmeans.predict(scaled_subscriber_df)[0]
)

print("\nK-MEANS PREDICTION VERIFICATION")
print("=" * 65)

print("Nearest-centroid result:", nearest_segment_id)
print("K-Means predict() result:", predicted_segment_id)

if nearest_segment_id == predicted_segment_id:
    print("VERIFICATION: PASSED")
else:
    print("VERIFICATION: FAILED")

print("\nFINAL ASSIGNMENT:")
print(segment_names[predicted_segment_id])
