# ============================================================
# PHASE 18.5 - UPDATED DATASET FINAL VALIDATION
# ============================================================

import pandas as pd
from pathlib import Path

# ============================================================
# 1. PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nifty50_updated_feature_engineered.csv"
)

# ============================================================
# 2. LOAD SAVED DATASET
# ============================================================

print("=" * 70)
print("PHASE 18.5 - UPDATED DATASET FINAL VALIDATION")
print("=" * 70)

df = pd.read_csv(DATA_FILE)

df["Date"] = pd.to_datetime(df["Date"])

print("\n1. DATASET INFORMATION")

print(f"Records: {len(df)}")
print(f"Features: {len(df.columns)}")
print(f"Earliest date: {df['Date'].min().date()}")
print(f"Latest date: {df['Date'].max().date()}")

# ============================================================
# 3. DUPLICATE CHECK
# ============================================================

print("\n2. DUPLICATE DATE CHECK")

duplicate_dates = df["Date"].duplicated().sum()

print(f"Duplicate dates: {duplicate_dates}")

# ============================================================
# 4. CHRONOLOGICAL CHECK
# ============================================================

print("\n3. CHRONOLOGICAL CHECK")

chronological = df["Date"].is_monotonic_increasing

print(f"Chronologically sorted: {chronological}")

# ============================================================
# 5. MISSING VALUE CHECK
# ============================================================

print("\n4. MISSING VALUE CHECK")

missing_values = df.isnull().sum()

print(missing_values[missing_values > 0])

# ============================================================
# 6. REQUIRED FEATURE CHECK
# ============================================================

print("\n5. REQUIRED FEATURES CHECK")

required_features = [
    "Daily_Return",
    "Lag_1",
    "Lag_2",
    "Lag_3",
    "Lag_5",
    "Lag_10",
    "MA_5",
    "MA_10",
    "MA_20",
    "MA_50",
    "EMA_12",
    "EMA_26",
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Histogram",
    "BB_Middle",
    "BB_Upper",
    "BB_Lower",
    "Rolling_Volatility_20",
    "Annualized_Volatility",
    "Rolling_Mean_Return_20",
    "Rolling_Std_Return_20",
    "Rolling_Sharpe_20",
    "Drawdown"
]

missing_features = [
    feature
    for feature in required_features
    if feature not in df.columns
]

if missing_features:
    print("Missing features:", missing_features)
else:
    print("All required features are present.")

# ============================================================
# 7. LATEST RECORD CHECK
# ============================================================

print("\n6. LATEST RECORD")

print(
    df.tail(1)
    .to_string(index=False)
)

# ============================================================
# 8. FINAL VALIDATION SUMMARY
# ============================================================

print("\n7. FINAL VALIDATION SUMMARY")

print(f"Dataset exists: {DATA_FILE.exists()}")
print(f"Records: {len(df)}")
print(f"Duplicate dates: {duplicate_dates}")
print(f"Chronological order: {chronological}")
print(f"Latest date: {df['Date'].max().date()}")

print("\n" + "=" * 70)
print("PHASE 18.5 - VALIDATION COMPLETED")
print("=" * 70)