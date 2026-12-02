
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "clean" / "churn_modeling_table.csv"
OUTPUT_DIR = BASE_DIR / "data" / "clean" / "churn_splits"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load modelling table
df = pd.read_csv(DATA_PATH)

# Define target and exclude identifiers and leakage columns
excluded_columns = [
    "subscriber_id",
    "closure_request_logged",
    "next_cycle_recharge_inr",
    "churned"
]

X = df.drop(columns=excluded_columns)
y = df["churned"]

# First split: 80% development data and 20% test data
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Second split: 75% training and 25% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.25,
    stratify=y_dev,
    random_state=42
)

# Save feature datasets
for name, data in [
    ("X_train", X_train),
    ("X_val", X_val),
    ("X_test", X_test)
]:
    data.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)

# Save target datasets
for name, data in [
    ("y_train", y_train),
    ("y_val", y_val),
    ("y_test", y_test)
]:
    data.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)

# Save test subscriber IDs separately for final test scores
test_ids = df.loc[X_test.index, ["subscriber_id"]]
test_ids.to_csv(OUTPUT_DIR / "test_subscriber_ids.csv", index=False)

# Display verification
print("EXACT 60:20:20 SPLIT COMPLETED")

for name, features, target in [
    ("Training", X_train, y_train),
    ("Validation", X_val, y_val),
    ("Testing", X_test, y_test)
]:
    print(f"\n{name}:")
    print("Rows:", len(features))
    print("Churners:", int(target.sum()))
    print("Non-churners:", int((target == 0).sum()))

print("\nExcluded columns:", excluded_columns)
print("\nFeature count:", X_train.shape[1])
print("\nSaved split files in:", OUTPUT_DIR)


# Save complete split rows for the leakage experiment.
# These files retain the two leakage columns separately.
full_train = df.loc[X_train.index].copy()
full_val = df.loc[X_val.index].copy()
full_test = df.loc[X_test.index].copy()

full_train.to_csv(OUTPUT_DIR / "train_full.csv", index=False)
full_val.to_csv(OUTPUT_DIR / "validation_full.csv", index=False)
full_test.to_csv(OUTPUT_DIR / "test_full.csv", index=False)

print("\nComplete split files saved for leakage testing.")
print("Training full:", full_train.shape)
print("Validation full:", full_val.shape)
print("Testing full:", full_test.shape)
