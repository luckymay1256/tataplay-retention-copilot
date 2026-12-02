
"""Build the Part B churn modelling table using shared feature engineering."""

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from features import (
    load_and_build_churn_features,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)

DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_PATH = DATA_DIR / "churn_modeling_table.csv"

modeling_table = load_and_build_churn_features(DATA_DIR)

modeling_table.to_csv(OUTPUT_PATH, index=False)

print("CHURN MODELLING TABLE CREATED")
print("Shape:", modeling_table.shape)

print("\nNumeric feature count:", len(NUMERIC_FEATURES))
print("Categorical feature count:", len(CATEGORICAL_FEATURES))

print("\nRecharge feature checks:")
print("Total successful recharges:", modeling_table["n_success_6m"].sum())
print("Total failed recharges:", modeling_table["n_failed_6m"].sum())
print("Missing recency values:", modeling_table["recency_days"].isna().sum())

print("\nTarget distribution:")
print(modeling_table["churned"].value_counts().sort_index())

print("\nMissing values in new features:")
print(
    modeling_table[
        ["n_success_6m", "n_failed_6m", "recency_days"]
    ].isna().sum()
)

print("\nSaved to:", OUTPUT_PATH)
