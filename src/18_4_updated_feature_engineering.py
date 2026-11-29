# ============================================================
# PHASE 18.4 — UPDATED FEATURE ENGINEERING
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path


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

PROCESSED_DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nifty50_feature_engineered_updated.csv"
)


# ============================================================
# 2. LOAD UPDATED RAW DATA
# ============================================================

print("=" * 70)
print("PHASE 18.4 — UPDATED FEATURE ENGINEERING")
print("=" * 70)

print("\n1. LOADING UPDATED RAW DATA")

df = pd.read_csv(RAW_DATA_FILE)

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date").reset_index(drop=True)

print(f"Records loaded: {len(df)}")
print(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")

print("\nRaw dataset columns:")
print(df.columns.tolist())


# ============================================================
# 3. BASIC DATA CHECK
# ============================================================

print("\n2. BASIC DATA VALIDATION")

print("\nMissing values:")
print(df.isnull().sum())

print(f"\nDuplicate dates: {df['Date'].duplicated().sum()}")

print("\nLatest 5 records:")

print(
    df.tail(5).to_string(index=False)
)


print("\n" + "=" * 70)
print("PHASE 18.4 — STEP 1 COMPLETED")
print("=" * 70)

# ============================================================
# 4. DAILY RETURN CALCULATION
# ============================================================

print("\n3. CALCULATING DAILY RETURNS")

df["Daily_Return"] = (
    df["Close"].pct_change() * 100
)

print("Daily_Return calculated successfully.")

print("\nLatest Daily Returns:")
print(
    df[["Date", "Close", "Daily_Return"]]
    .tail(5)
    .to_string(index=False)
)


# ============================================================
# 5. LAG FEATURES
# ============================================================

print("\n4. CREATING LAG FEATURES")

lag_periods = [1, 2, 3, 5, 10]

for lag in lag_periods:

    df[f"Lag_{lag}"] = df["Daily_Return"].shift(lag)

print("Lag features created:")

print([
    f"Lag_{lag}"
    for lag in lag_periods
])


print("\nLatest Lag Values:")

print(
    df[
        [
            "Date",
            "Daily_Return",
            "Lag_1",
            "Lag_2",
            "Lag_3",
            "Lag_5",
            "Lag_10"
        ]
    ]
    .tail(5)
    .to_string(index=False)
)


# ============================================================
# 6. VALIDATION
# ============================================================

print("\n5. FEATURE VALIDATION")

lag_columns = [
    "Daily_Return",
    "Lag_1",
    "Lag_2",
    "Lag_3",
    "Lag_5",
    "Lag_10"
]

print("\nMissing values in return and lag features:")

print(df[lag_columns].isnull().sum())


print("\n" + "=" * 70)
print("PHASE 18.4 — STEP 2 COMPLETED")
print("=" * 70)

# ============================================================
# 7. MOVING AVERAGES
# ============================================================

print("\n6. CALCULATING MOVING AVERAGES")

moving_average_periods = [5, 10, 20, 50]

for period in moving_average_periods:

    df[f"MA_{period}"] = (
        df["Close"]
        .rolling(window=period)
        .mean()
    )

print("Moving averages created successfully.")

print([
    f"MA_{period}"
    for period in moving_average_periods
])


# ============================================================
# 8. EXPONENTIAL MOVING AVERAGES
# ============================================================

print("\n7. CALCULATING EXPONENTIAL MOVING AVERAGES")

df["EMA_12"] = (
    df["Close"]
    .ewm(span=12, adjust=False)
    .mean()
)

df["EMA_26"] = (
    df["Close"]
    .ewm(span=26, adjust=False)
    .mean()
)

print("EMA_12 and EMA_26 calculated successfully.")


# ============================================================
# 9. FEATURE VALIDATION
# ============================================================

print("\n8. MOVING AVERAGE VALIDATION")

ma_columns = [
    "MA_5",
    "MA_10",
    "MA_20",
    "MA_50",
    "EMA_12",
    "EMA_26"
]

print("\nLatest moving average values:")

print(
    df[
        ["Date", "Close"] + ma_columns
    ]
    .tail(10)
    .to_string(index=False)
)


print("\nMissing values in moving average features:")

print(df[ma_columns].isnull().sum())


print("\n" + "=" * 70)
print("PHASE 18.4 — STEP 3 COMPLETED")
print("=" * 70)

# ============================================================
# 9. CALCULATING RSI (14)
# ============================================================

print("\n9. CALCULATING RSI (14)")

# Calculate price changes
delta = df["Close"].diff()

# Separate gains and losses
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

# Calculate average gain and average loss
avg_gain = gain.rolling(window=14).mean()
avg_loss = loss.rolling(window=14).mean()

# Calculate Relative Strength
rs = avg_gain / avg_loss

# Calculate RSI
df["RSI_14"] = 100 - (100 / (1 + rs))

print("RSI_14 calculated successfully.")

print("\nLatest RSI values:")

print(
    df[["Date", "Close", "RSI_14"]]
    .tail(10)
    .to_string(index=False)
)

print("\nMissing values in RSI:")

print(df["RSI_14"].isnull().sum())

print("\n" + "=" * 70)
print("PHASE 18.4 - STEP 4 COMPLETED")
print("=" * 70)

# ============================================================
# 10. CALCULATING MACD
# ============================================================

print("\n10. CALCULATING MACD")

# Calculate MACD line
df["MACD"] = df["EMA_12"] - df["EMA_26"]

# Calculate Signal Line
df["MACD_Signal"] = df["MACD"].ewm(
    span=9,
    adjust=False
).mean()

# Calculate MACD Histogram
df["MACD_Histogram"] = (
    df["MACD"] - df["MACD_Signal"]
)

print("MACD indicators calculated successfully.")

print("\nLatest MACD values:")

print(
    df[
        [
            "Date",
            "Close",
            "MACD",
            "MACD_Signal",
            "MACD_Histogram"
        ]
    ]
    .tail(10)
    .to_string(index=False)
)

print("\nMissing values in MACD features:")

print(
    df[
        [
            "MACD",
            "MACD_Signal",
            "MACD_Histogram"
        ]
    ].isnull().sum()
)

print("\n" + "=" * 70)
print("PHASE 18.4 - STEP 5 COMPLETED")
print("=" * 70)

# ============================================================
# 11. CALCULATING BOLLINGER BANDS
# ============================================================

print("\n11. CALCULATING BOLLINGER BANDS")

# Middle Band: 20-day moving average
df["BB_Middle"] = df["Close"].rolling(window=20).mean()

# Standard deviation: 20-day rolling standard deviation
df["BB_Std"] = df["Close"].rolling(window=20).std()

# Upper Band
df["BB_Upper"] = (
    df["BB_Middle"] + (2 * df["BB_Std"])
)

# Lower Band
df["BB_Lower"] = (
    df["BB_Middle"] - (2 * df["BB_Std"])
)

print("Bollinger Bands calculated successfully.")

print("\nLatest Bollinger Band values:")

print(
    df[
        [
            "Date",
            "Close",
            "BB_Middle",
            "BB_Std",
            "BB_Upper",
            "BB_Lower"
        ]
    ]
    .tail(10)
    .to_string(index=False)
)

print("\nMissing values in Bollinger Bands:")

print(
    df[
        [
            "BB_Middle",
            "BB_Std",
            "BB_Upper",
            "BB_Lower"
        ]
    ].isnull().sum()
)

print("\n" + "=" * 70)
print("PHASE 18.4 - STEP 6 COMPLETED")
print("=" * 70)

# ============================================================
# 12. CALCULATING ROLLING VOLATILITY AND RISK FEATURES
# ============================================================

print("\n12. CALCULATING ROLLING VOLATILITY AND RISK FEATURES")

# Rolling volatility (20-day)
df["Rolling_Volatility_20"] = df["Daily_Return"].rolling(window=20).std()

# Annualized volatility
df["Annualized_Volatility"] = df["Rolling_Volatility_20"] * (252 ** 0.5)

# Rolling mean return (20-day)
df["Rolling_Mean_Return_20"] = df["Daily_Return"].rolling(window=20).mean()

# Rolling standard deviation of returns (20-day)
df["Rolling_Std_Return_20"] = df["Daily_Return"].rolling(window=20).std()

# Rolling Sharpe ratio (20-day)
df["Rolling_Sharpe_20"] = (
    df["Rolling_Mean_Return_20"] /
    df["Rolling_Std_Return_20"]
)

# Calculate drawdown
df["Peak"] = df["Close"].cummax()

df["Drawdown"] = (
    (df["Close"] - df["Peak"]) / df["Peak"]
) * 100

print("Rolling volatility and risk features calculated successfully.")

# Display latest values
risk_columns = [
    "Date",
    "Close",
    "Daily_Return",
    "Rolling_Volatility_20",
    "Annualized_Volatility",
    "Rolling_Mean_Return_20",
    "Rolling_Std_Return_20",
    "Rolling_Sharpe_20",
    "Drawdown"
]

print("\nLatest Risk Feature Values:")

print(
    df[risk_columns]
    .tail(10)
    .to_string(index=False)
)

print("\nMissing values in risk features:")

risk_features = [
    "Rolling_Volatility_20",
    "Annualized_Volatility",
    "Rolling_Mean_Return_20",
    "Rolling_Std_Return_20",
    "Rolling_Sharpe_20",
    "Drawdown"
]

print(df[risk_features].isnull().sum())

print("\n" + "=" * 70)
print("PHASE 18.4 - STEP 7 COMPLETED")
print("=" * 70)

# ============================================================
# 13. FEATURE ENGINEERING SUMMARY & VALIDATION
# ============================================================

print("\n13. FEATURE ENGINEERING SUMMARY & VALIDATION")

# ------------------------------------------------------------
# 1. DATASET DIMENSIONS
# ------------------------------------------------------------

print("\n1. DATASET DIMENSIONS")

print(f"Total rows: {df.shape[0]}")
print(f"Total columns: {df.shape[1]}")


# ------------------------------------------------------------
# 2. FEATURE LIST
# ------------------------------------------------------------

print("\n2. AVAILABLE FEATURES")

print(df.columns.tolist())


# ------------------------------------------------------------
# 3. MISSING VALUE SUMMARY
# ------------------------------------------------------------

print("\n3. MISSING VALUE SUMMARY")

missing_summary = df.isnull().sum()

missing_summary = missing_summary[missing_summary > 0]

print(missing_summary)


# ------------------------------------------------------------
# 4. DUPLICATE DATE CHECK
# ------------------------------------------------------------

print("\n4. DUPLICATE DATE CHECK")

duplicate_dates = df["Date"].duplicated().sum()

print(f"Duplicate dates: {duplicate_dates}")


# ------------------------------------------------------------
# 5. CHRONOLOGICAL ORDER CHECK
# ------------------------------------------------------------

print("\n5. CHRONOLOGICAL ORDER CHECK")

chronological = df["Date"].is_monotonic_increasing

print(f"Chronologically sorted: {chronological}")


# ------------------------------------------------------------
# 6. LATEST DATA CHECK
# ------------------------------------------------------------

print("\n6. LATEST DATA CHECK")

print(f"Earliest date: {df['Date'].min().date()}")
print(f"Latest date: {df['Date'].max().date()}")

print("\nLatest 5 records:")

print(
    df.tail(5)
    .to_string(index=False)
)


# ------------------------------------------------------------
# 7. FINAL SUMMARY
# ------------------------------------------------------------

print("\n7. FINAL SUMMARY")

print(f"Total records: {len(df)}")
print(f"Total features: {len(df.columns)}")
print(f"Duplicate dates: {duplicate_dates}")
print(f"Chronologically sorted: {chronological}")

print("\n" + "=" * 70)
print("PHASE 18.4 - STEP 8 COMPLETED")
print("=" * 70)

# ============================================================
# 13. SAVE UPDATED FEATURE-ENGINEERED DATASET
# ============================================================

print("\n13. SAVING UPDATED FEATURE DATASET")

PROCESSED_DATA_FILE = PROJECT_ROOT / "data" / "processed" / "nifty50_updated_feature_engineered.csv"

df.to_csv(PROCESSED_DATA_FILE, index=False)

print("Updated dataset saved successfully.")
print(f"File location: {PROCESSED_DATA_FILE}")
print(f"Total records: {len(df)}")
print(f"Total features: {len(df.columns)}")
print(f"Latest date: {df['Date'].max().date()}")

print("\n" + "=" * 70)
print("PHASE 18.4 - STEP 9 COMPLETED")
print("=" * 70)

# ============================================================
# 14. ADD TIME-BASED FEATURES
# ============================================================

print("\n14. ADDING TIME-BASED FEATURES")

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month

print("Year and Month features created successfully.")

print("\nLatest time-based features:")
print(df[["Date", "Year", "Month"]].tail(10).to_string(index=False))

print("\nMissing values in time-based features:")
print(df[["Year", "Month"]].isnull().sum())