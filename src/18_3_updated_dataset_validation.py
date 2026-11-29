# ============================================================
# PHASE 18.3 — UPDATED DATASET VALIDATION
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "nifty50_historical_data.csv"
)

print("=" * 70)
print("PHASE 18.3 — UPDATED DATASET VALIDATION")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv(DATA_FILE)

print("\n1. DATASET INFORMATION")
print("-" * 70)

print(f"Total rows: {len(df)}")
print(f"Total columns: {len(df.columns)}")
print(f"Columns: {list(df.columns)}")

# ------------------------------------------------------------
# 2. IDENTIFY DATE COLUMN
# ------------------------------------------------------------

date_column = "Date" if "Date" in df.columns else "Price"

df[date_column] = pd.to_datetime(
    df[date_column],
    errors="coerce"
)

print("\n2. DATE RANGE")
print("-" * 70)

print(f"Earliest date: {df[date_column].min()}")
print(f"Latest date:   {df[date_column].max()}")

# ------------------------------------------------------------
# 3. DUPLICATE AUDIT
# ------------------------------------------------------------

print("\n3. DUPLICATE AUDIT")
print("-" * 70)

duplicate_dates = df[date_column].duplicated().sum()

print(f"Duplicate dates: {duplicate_dates}")

# ------------------------------------------------------------
# 4. MISSING VALUE AUDIT
# ------------------------------------------------------------

print("\n4. MISSING VALUE AUDIT")
print("-" * 70)

missing_values = df.isnull().sum()

print(missing_values)

# ------------------------------------------------------------
# 5. OHLC VALIDATION
# ------------------------------------------------------------

print("\n5. OHLC VALIDATION")
print("-" * 70)

required_columns = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume"
]

for column in required_columns:

    if column in df.columns:
        print(f"{column}: AVAILABLE")
    else:
        print(f"{column}: MISSING")

# ------------------------------------------------------------
# 6. INVALID PRICE CHECK
# ------------------------------------------------------------

print("\n6. INVALID PRICE CHECK")
print("-" * 70)

if all(col in df.columns for col in ["Open", "High", "Low", "Close"]):

    invalid_prices = df[
        (df["High"] < df["Low"]) |
        (df["High"] < df["Open"]) |
        (df["High"] < df["Close"]) |
        (df["Low"] > df["Open"]) |
        (df["Low"] > df["Close"])
    ]

    print(f"Invalid OHLC records: {len(invalid_prices)}")

# ------------------------------------------------------------
# 7. CHRONOLOGICAL ORDER
# ------------------------------------------------------------

print("\n7. CHRONOLOGICAL ORDER")
print("-" * 70)

chronological = df[date_column].is_monotonic_increasing

print(f"Chronologically sorted: {chronological}")

# ------------------------------------------------------------
# 8. LATEST RECORDS
# ------------------------------------------------------------

print("\n8. LATEST 10 RECORDS")
print("-" * 70)

print(
    df.sort_values(date_column)
      .tail(10)
      .to_string(index=False)
)

# ------------------------------------------------------------
# 9. FINAL VALIDATION SUMMARY
# ------------------------------------------------------------

print("\n9. FINAL VALIDATION SUMMARY")
print("=" * 70)

print(f"Total records: {len(df)}")
print(f"Latest date: {df[date_column].max().date()}")
print(f"Duplicate dates: {duplicate_dates}")
print(f"Missing values: {df.isnull().sum().sum()}")
print(f"Chronologically sorted: {chronological}")

print("\nPHASE 18.3 VALIDATION COMPLETED")
print("=" * 70)