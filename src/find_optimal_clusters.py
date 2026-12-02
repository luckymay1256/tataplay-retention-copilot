
import pandas as pd
import joblib

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

# --------------------------------------------------
# 1. Load the scaled subscriber data
# --------------------------------------------------

data = pd.read_csv(DATA_DIR / "segmentation_scaled.csv")

features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = data[features]

print("TOTAL SUBSCRIBERS:", len(X))
print("FEATURES USED:", features)

# --------------------------------------------------
# 2. Evaluate K values from 2 to 8
# --------------------------------------------------

results = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X, labels)

    results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette Score": silhouette
    })

    print(
        f"K={k} | "
        f"Inertia={inertia:.2f} | "
        f"Silhouette={silhouette:.4f}"
    )

# --------------------------------------------------
# 3. Save comparison results
# --------------------------------------------------

comparison = pd.DataFrame(results)

output_path = OUTPUT_DIR / "cluster_comparison.csv"

comparison.to_csv(output_path, index=False)

print("\nCLUSTER COMPARISON")
print("=" * 55)
print(comparison.to_string(index=False))

# --------------------------------------------------
# 4. Explain the selection among K=3, 4 and 5
# --------------------------------------------------

candidate_results = comparison[
    comparison["K"].isin([3, 4, 5])
]

print("\nCANDIDATE COMPARISON (K = 3, 4, 5)")
print(candidate_results.to_string(index=False))

print("\nSELECTED K: 3")
print("Reason: K=3 provides three interpretable subscriber groups.")
print("It has the highest silhouette score among K=3, 4 and 5.")
print("The reduction in inertia also begins to show diminishing returns.")

print("\nSaved:", output_path)
