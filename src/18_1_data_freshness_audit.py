# ============================================================
# PHASE 18.1 — DATA FRESHNESS AUDIT
# ============================================================

import pandas as pd
from pathlib import Path
from datetime import datetime

# ============================================================
# 1. PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "nifty50_historical_data.csv"
)

# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 70)
print("PHASE 18.1 — DATA FRESHNESS AUDIT")
print("=" * 70)

if not RAW_DATA_FILE.exists():

    print("\nERROR: Raw dataset not found!")
    print(RAW_DATA_FILE)

    raise FileNotFoundError(RAW_DATA_FILE)

df = pd.read_csv(RAW_DATA_FILE)

print("\n1. DATASET INFORMATION")
print("-" * 70)

print(f"File location: {RAW_DATA_FILE}")
print(f"Total rows: {len(df):,}")
print(f"Total columns: {len(df.columns)}")

print("\nColumn names:")
print(df.columns.tolist())

# ============================================================
# 3. IDENTIFY DATE COLUMN
# ============================================================

date_column = None

# First, check whether Date is a regular column
for column in df.columns:

    if str(column).lower() in ["date", "datetime", "timestamp"]:

        date_column = column
        break

# If Date is not a regular column, check the CSV index
if date_column is None:

    first_column = df.columns[0]

    possible_dates = pd.to_datetime(
        df[first_column],
        errors="coerce"
    )

    if possible_dates.notna().sum() > len(df) * 0.80:

        date_column = first_column

        print(
            f"\nDate column detected from first column: "
            f"{date_column}"
        )

    else:

        print("\nERROR: Date column could not be identified.")

        print("Available columns:", df.columns.tolist())

        raise ValueError(
            "Unable to identify the date column."
        )

# ============================================================
# 4. CONVERT DATE COLUMN
# ============================================================

df[date_column] = pd.to_datetime(
    df[date_column],
    errors="coerce"
)

invalid_dates = df[date_column].isna().sum()

df = df.dropna(subset=[date_column])

# ============================================================
# 5. DATE RANGE
# ============================================================

earliest_date = df[date_column].min()
latest_date = df[date_column].max()

today = pd.Timestamp.today().normalize()

calendar_days_stale = (
    today - latest_date.normalize()
).days

print("\n2. DATE RANGE")
print("-" * 70)

print(f"Earliest date: {earliest_date}")
print(f"Latest date:   {latest_date}")
print(f"Today's date:  {today}")

print(
    f"Calendar days since latest data: "
    f"{calendar_days_stale}"
)

print(f"Invalid dates removed for audit: {invalid_dates}")

# ============================================================
# 6. DUPLICATE DATE AUDIT
# ============================================================

duplicate_dates = df[date_column].duplicated().sum()

print("\n3. DUPLICATE DATE AUDIT")
print("-" * 70)

print(f"Duplicate dates: {duplicate_dates}")

if duplicate_dates > 0:

    print("\nDuplicate date records:")

    print(
        df[df[date_column].duplicated(keep=False)]
        .sort_values(date_column)
        .head(20)
    )

# ============================================================
# 7. SORTING AUDIT
# ============================================================

is_sorted = df[date_column].is_monotonic_increasing

print("\n4. DATE SORTING AUDIT")
print("-" * 70)

print(f"Chronologically sorted: {is_sorted}")

# ============================================================
# 8. LATEST RECORDS
# ============================================================

print("\n5. LATEST AVAILABLE RECORDS")
print("-" * 70)

latest_records = (
    df.sort_values(date_column)
    .tail(10)
)

print(latest_records.to_string(index=False))

# ============================================================
# 9. REQUIRED OHLCV COLUMNS
# ============================================================

required_columns = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume"
]

print("\n6. OHLCV COLUMN AUDIT")
print("-" * 70)

for column in required_columns:

    if column in df.columns:

        print(f"{column}: AVAILABLE")

    else:

        print(f"{column}: MISSING")

# ============================================================
# 10. MISSING VALUES
# ============================================================

print("\n7. MISSING VALUE AUDIT")
print("-" * 70)

missing_values = df.isnull().sum()

missing_values = missing_values[
    missing_values > 0
]

if missing_values.empty:

    print("No missing values detected.")

else:

    print(missing_values)

# ============================================================
# 11. FINAL AUDIT SUMMARY
# ============================================================

print("\n8. FINAL AUDIT SUMMARY")
print("=" * 70)

print(f"Total records: {len(df):,}")
print(f"Latest data date: {latest_date.date()}")
print(f"Calendar days stale: {calendar_days_stale}")
print(f"Duplicate dates: {duplicate_dates}")
print(f"Chronologically sorted: {is_sorted}")

if calendar_days_stale <= 5:

    print("\nDATA STATUS: RECENT")

elif calendar_days_stale <= 30:

    print("\nDATA STATUS: NEEDS UPDATE")

else:

    print("\nDATA STATUS: STALE — UPDATE REQUIRED")

print("=" * 70)

print("\nPHASE 18.1 AUDIT COMPLETED")
print("=" * 70)