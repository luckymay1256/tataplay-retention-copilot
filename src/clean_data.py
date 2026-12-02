
import pandas as pd
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("TATA PLAY - DATA CLEANING")
print("=" * 60)

# --------------------------------------------------
# 1. CLEAN SUBSCRIBER DATA
# --------------------------------------------------

subs = pd.read_csv(RAW_DIR / "subscribers.csv")

print("\nOriginal subscriber rows:", len(subs))

# Remove exact duplicate rows
subs = subs.drop_duplicates()

# Remove duplicate subscriber IDs, keeping the first record
subs = subs.drop_duplicates(subset="subscriber_id", keep="first")

# Standardize city names
city_mapping = {
    "chennai": "Chennai",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

subs["city"] = (
    subs["city"].astype(str).str.strip().str.lower()
    .map(city_mapping)
)

# Convert age into numeric values
subs["age"] = pd.to_numeric(subs["age"], errors="coerce")

# Mark impossible ages as missing
subs.loc[
    (subs["age"] < 18) | (subs["age"] > 70),
    "age"
] = pd.NA


# Standardize payment mode
subs["payment_mode"] = (
    subs["payment_mode"].astype("string")
    .str.strip().str.title()
)

# Standardize auto-renew values
subs["auto_renew"] = (
    subs["auto_renew"].astype(str).str.strip().str.lower()
    .replace({
        "y": "Yes",
        "yes": "Yes",
        "n": "No",
        "no": "No"
    })
)

# Save cleaned subscriber data
subs.to_csv(CLEAN_DIR / "subscribers.csv", index=False)

print("Cleaned subscriber rows:", len(subs))


# --------------------------------------------------
# 2. CLEAN RECHARGE DATA
# --------------------------------------------------

rech = pd.read_csv(RAW_DIR / "recharges.csv")

print("\nOriginal recharge rows:", len(rech))

# Remove exact duplicate recharge records
rech = rech.drop_duplicates()

# Remove recharge records without a valid subscriber
valid_subscriber_ids = set(subs["subscriber_id"])

rech = rech[
    rech["subscriber_id"].isin(valid_subscriber_ids)
].copy()

# Convert recharge amounts such as INR 299 into numeric values
rech["amount_inr"] = (
    rech["amount_inr"].astype(str)
    .str.replace("INR", "", regex=False)
    .str.strip()
)

rech["amount_inr"] = pd.to_numeric(
    rech["amount_inr"], errors="coerce"
)

# Standardize recharge status
rech["status"] = (
    rech["status"].astype(str).str.strip().str.lower()
)

# Convert recharge dates
rech["recharge_date"] = pd.to_datetime(
    rech["recharge_date"], errors="coerce"
)

# Remove records with invalid essential fields
rech = rech.dropna(
    subset=["recharge_id", "subscriber_id",
            "recharge_date", "amount_inr"]
)

# Store dates in YYYY-MM-DD format
rech["recharge_date"] = (
    rech["recharge_date"].dt.strftime("%Y-%m-%d")
)

# Save cleaned recharge data
rech.to_csv(CLEAN_DIR / "recharges.csv", index=False)

print("Cleaned recharge rows:", len(rech))


# --------------------------------------------------
# 3. CLEAN TICKET DATA
# --------------------------------------------------

tickets = pd.read_csv(RAW_DIR / "tickets.csv")

print("\nOriginal ticket rows:", len(tickets))

tickets["text"] = tickets["text"].astype(str).str.strip()

# Mark unreadable tickets
tickets["is_readable"] = tickets["text"] != "..."

# Save cleaned ticket data
tickets.to_csv(CLEAN_DIR / "tickets_clean.csv", index=False)

print("Unreadable tickets:", (~tickets["is_readable"]).sum())
print("Cleaned ticket rows:", len(tickets))


# --------------------------------------------------
# 4. COPY PLAN DATA
# --------------------------------------------------

plans = pd.read_csv(RAW_DIR / "plans.csv")

plans.to_csv(CLEAN_DIR / "plans.csv", index=False)

print("\nCleaned plan rows:", len(plans))


# --------------------------------------------------
# 5. FINAL CLEANING SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("DATA CLEANING COMPLETED")
print("=" * 60)

for file in CLEAN_DIR.glob("*.csv"):
    df = pd.read_csv(file)
    print(f"{file.name}: {len(df)} rows")
