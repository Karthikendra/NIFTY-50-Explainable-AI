# ============================================================
# PHASE 18.2 — HISTORICAL DATA UPDATE ENGINE
# ============================================================

import pandas as pd
import yfinance as yf
from pathlib import Path
from datetime import datetime
import shutil


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "nifty50_historical_data.csv"
)

BACKUP_DIR = PROJECT_ROOT / "data" / "backups"

BACKUP_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. DOWNLOAD LATEST DATA
# ============================================================

print("=" * 70)
print("PHASE 18.2 — HISTORICAL DATA UPDATE ENGINE")
print("=" * 70)

print("\n1. DOWNLOADING LATEST NIFTY 50 DATA")

ticker = "^NSEI"

latest_data = yf.download(
    ticker,
    period="1mo",
    interval="1d",
    auto_adjust=False,
    progress=False
)

if latest_data.empty:
    raise ValueError(
        "Download failed. No new market data received."
    )

print(f"Downloaded records: {len(latest_data)}")


# ============================================================
# 3. CLEAN DOWNLOADED DATA
# ============================================================

print("\n2. CLEANING DOWNLOADED DATA")

# Handle Yahoo Finance MultiIndex columns
if isinstance(latest_data.columns, pd.MultiIndex):

    latest_data.columns = latest_data.columns.get_level_values(0)

latest_data = latest_data.reset_index()

latest_data.columns = [
    str(column).strip()
    for column in latest_data.columns
]

# Rename columns to match project dataset
latest_data = latest_data.rename(
    columns={
        "Date": "Date",
        "Open": "Open",
        "High": "High",
        "Low": "Low",
        "Close": "Close",
        "Adj Close": "Adj Close",
        "Volume": "Volume"
    }
)

# Ensure Date is datetime
latest_data["Date"] = pd.to_datetime(
    latest_data["Date"],
    errors="coerce"
)

latest_data = latest_data.dropna(
    subset=["Date"]
)

# Remove timezone if present
if latest_data["Date"].dt.tz is not None:

    latest_data["Date"] = (
        latest_data["Date"]
        .dt.tz_localize(None)
    )

# Remove unnecessary columns if present
latest_data = latest_data.drop(
    columns=["Dividends", "Stock Splits"],
    errors="ignore"
)

print("Downloaded data cleaned successfully.")


# ============================================================
# 4. VALIDATE DOWNLOADED DATA
# ============================================================

print("\n3. DATA VALIDATION")

required_columns = [
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume"
]

missing_columns = [
    column
    for column in required_columns
    if column not in latest_data.columns
]

if missing_columns:

    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Check missing values
missing_values = latest_data[
    required_columns
].isnull().sum()

print("\nMissing Values:")

print(missing_values)

# Check duplicate dates
duplicate_dates = latest_data["Date"].duplicated().sum()

print(f"\nDuplicate dates: {duplicate_dates}")

# Remove duplicates
latest_data = latest_data.drop_duplicates(
    subset="Date",
    keep="last"
)

# Sort chronologically
latest_data = latest_data.sort_values(
    "Date"
).reset_index(drop=True)


# ============================================================
# 5. VALIDATE OHLC DATA
# ============================================================

print("\n4. OHLC VALIDATION")

invalid_ohlc = latest_data[
    (latest_data["High"] < latest_data["Low"]) |
    (latest_data["High"] < latest_data["Open"]) |
    (latest_data["High"] < latest_data["Close"]) |
    (latest_data["Low"] > latest_data["Open"]) |
    (latest_data["Low"] > latest_data["Close"])
]

print(
    f"Invalid OHLC records: {len(invalid_ohlc)}"
)

if len(invalid_ohlc) > 0:

    raise ValueError(
        "Invalid OHLC records detected. "
        "Update stopped."
    )


# ============================================================
# 6. LOAD EXISTING DATASET
# ============================================================

print("\n5. LOADING EXISTING DATASET")

if not RAW_DATA_FILE.exists():

    raise FileNotFoundError(
        f"Dataset not found: {RAW_DATA_FILE}"
    )

existing_data = pd.read_csv(
    RAW_DATA_FILE
)

print(
    f"Existing records: {len(existing_data)}"
)


# ============================================================
# 7. IDENTIFY DATE COLUMN
# ============================================================

print("\n6. IDENTIFYING DATE COLUMN")

# Detect possible date columns
possible_date_columns = [
    "Date",
    "date",
    "Datetime",
    "datetime",
    "Unnamed: 0"
]

date_column = None

for column in possible_date_columns:

    if column in existing_data.columns:

        date_column = column
        break


# If date column is not found, inspect first column
if date_column is None:

    first_column = existing_data.columns[0]

    possible_dates = pd.to_datetime(
        existing_data[first_column],
        errors="coerce"
    )

    valid_date_count = possible_dates.notna().sum()

    if valid_date_count > len(existing_data) * 0.80:

        date_column = first_column

        print(
            f"Date column detected from first column: "
            f"{date_column}"
        )


# Final validation
if date_column is None:

    print("ERROR: Date column could not be identified.")

    print(
        "Available columns:",
        existing_data.columns.tolist()
    )

    raise ValueError(
        "Date column not found in existing dataset."
    )


# Convert detected column into datetime
existing_data["Date"] = pd.to_datetime(
    existing_data[date_column],
    errors="coerce"
)


# Remove invalid dates
existing_data = existing_data.dropna(
    subset=["Date"]
)


# Remove original date column if different
if date_column != "Date":

    existing_data = existing_data.drop(
        columns=[date_column]
    )


# Normalize dates
existing_data["Date"] = (
    existing_data["Date"]
    .dt.tz_localize(None)
)


print(f"Detected date column: {date_column}")

print(
    f"Existing dataset date range: "
    f"{existing_data['Date'].min()} "
    f"to "
    f"{existing_data['Date'].max()}"
)

print(
    f"Existing valid records: "
    f"{len(existing_data)}"
)

# ============================================================
# 8. CREATE BACKUP
# ============================================================

print("\n7. CREATING DATA BACKUP")

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

backup_file = (
    BACKUP_DIR
    / f"nifty50_backup_{timestamp}.csv"
)

shutil.copy2(
    RAW_DATA_FILE,
    backup_file
)

print(f"Backup created:\n{backup_file}")


# ============================================================
# 9. MERGE DATASETS
# ============================================================

print("\n8. MERGING HISTORICAL DATA")

# Make existing date column consistent
existing_data["Date"] = pd.to_datetime(
    existing_data["Date"],
    errors="coerce"
)

existing_data = existing_data.dropna(
    subset=["Date"]
)

# Normalize new dataset
latest_data["Date"] = pd.to_datetime(
    latest_data["Date"]
)

# Combine
combined_data = pd.concat(
    [
        existing_data,
        latest_data
    ],
    ignore_index=True,
    sort=False
)

# Remove duplicate dates
combined_data = combined_data.drop_duplicates(
    subset="Date",
    keep="last"
)

# Sort chronologically
combined_data = combined_data.sort_values(
    "Date"
).reset_index(drop=True)


# ============================================================
# 10. FINAL VALIDATION
# ============================================================

print("\n9. FINAL DATASET VALIDATION")

print(
    f"Original records: {len(existing_data)}"
)

print(
    f"Downloaded records: {len(latest_data)}"
)

print(
    f"Updated records: {len(combined_data)}"
)

print(
    f"Duplicate dates: "
    f"{combined_data['Date'].duplicated().sum()}"
)

print(
    f"Earliest date: "
    f"{combined_data['Date'].min()}"
)

print(
    f"Latest date: "
    f"{combined_data['Date'].max()}"
)

print(
    f"Chronologically sorted: "
    f"{combined_data['Date'].is_monotonic_increasing}"
)


# ============================================================
# 11. SAVE UPDATED DATASET
# ============================================================

print("\n10. SAVING UPDATED DATASET")

combined_data.to_csv(
    RAW_DATA_FILE,
    index=False
)

print(
    f"\nUpdated dataset saved successfully:\n"
    f"{RAW_DATA_FILE}"
)


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("PHASE 18.2 COMPLETED SUCCESSFULLY")

print("=" * 70)

print(f"\nBackup location:\n{backup_file}")

print(f"\nUpdated dataset:\n{RAW_DATA_FILE}")

print(f"\nTotal records: {len(combined_data)}")

print(
    f"Latest available date: "
    f"{combined_data['Date'].max().date()}"
)

print("\nNext step: Phase 18.3 — Updated Dataset Validation")

print("=" * 70)