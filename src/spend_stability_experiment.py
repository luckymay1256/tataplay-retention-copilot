
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

# --------------------------------------------------
# 1. Load eligible subscribers
# --------------------------------------------------

df = pd.read_csv(DATA_DIR / "subscribers.csv")
df = df[df["churned"] == 0].copy()

features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

X = df[features]
y = df[target]

# --------------------------------------------------
# 2. Create the same training split as the spend model
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("TRAINING ROWS:", len(X_train))
print("SUBSAMPLE SIZE:", int(len(X_train) * 0.8))

# --------------------------------------------------
# 3. Prepare the two required pipelines
# --------------------------------------------------

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=30))
])

linear_coefficients = []
ridge_coefficients = []

# --------------------------------------------------
# 4. Fit five 80% subsamples
# --------------------------------------------------

for random_state in range(5):

    X_subsample = X_train.sample(
        frac=0.8,
        random_state=random_state
    )

    y_subsample = y_train.loc[X_subsample.index]

    # Linear Regression
    linear_pipeline.fit(X_subsample, y_subsample)

    linear_coefficient = (
        linear_pipeline.named_steps["model"].coef_[
            features.index("hours_watched_per_week")
        ]
    )

    linear_coefficients.append(linear_coefficient)

    # Ridge Regression
    ridge_pipeline.fit(X_subsample, y_subsample)

    ridge_coefficient = (
        ridge_pipeline.named_steps["model"].coef_[
            features.index("hours_watched_per_week")
        ]
    )

    ridge_coefficients.append(ridge_coefficient)

    print(f"\nRandom state: {random_state}")
    print("Linear coefficient:", round(linear_coefficient, 6))
    print("Ridge coefficient:", round(ridge_coefficient, 6))

# --------------------------------------------------
# 5. Calculate population standard deviations
# --------------------------------------------------

linear_std = np.std(linear_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\nSTABILITY EXPERIMENT RESULTS")
print("=" * 60)

print(
    "Linear Regression coefficient standard deviation:",
    round(linear_std, 6)
)

print(
    "Ridge Regression coefficient standard deviation:",
    round(ridge_std, 6)
)

print("\nSTANDARD DEVIATION METHOD: Population (ddof=0)")

# --------------------------------------------------
# 6. Save results
# --------------------------------------------------

stability_results = pd.DataFrame({
    "random_state": range(5),
    "linear_hours_coefficient": linear_coefficients,
    "ridge_hours_coefficient": ridge_coefficients
})

stability_results.to_csv(
    OUTPUT_DIR / "spend_stability_results.csv",
    index=False
)

summary = pd.DataFrame({
    "model": ["Linear Regression", "Ridge Regression"],
    "coefficient_std_population": [linear_std, ridge_std]
})

summary.to_csv(
    OUTPUT_DIR / "spend_stability_summary.csv",
    index=False
)

print("\nFILES SAVED:")
print("outputs/spend_stability_results.csv")
print("outputs/spend_stability_summary.csv")

print("\nSTABILITY EXPERIMENT COMPLETED")
