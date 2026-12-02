
import sqlite3
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_DIR = BASE_DIR / "data" / "clean"
DB_PATH = BASE_DIR / "data" / "tataplay.db"

# Connect to SQLite database
conn = sqlite3.connect(DB_PATH)

# Load cleaned CSV files
subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
plans = pd.read_csv(CLEAN_DIR / "plans.csv")

# Write data into SQLite tables
subscribers.to_sql("subscribers", conn, if_exists="replace", index=False)
recharges.to_sql("recharges", conn, if_exists="replace", index=False)
plans.to_sql("plans", conn, if_exists="replace", index=False)

# Verify the tables and their row counts
cursor = conn.cursor()

print("DATABASE CREATED SUCCESSFULLY")
print("\nTables and row counts:")

for table in ["subscribers", "recharges", "plans"]:
    cursor.execute(f"SELECT COUNT(*) FROM {table}")
    count = cursor.fetchone()[0]
    print(f"{table}: {count} rows")

conn.close()
