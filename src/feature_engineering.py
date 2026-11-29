# ==================================================
# PHASE 5: FEATURE ENGINEERING
# TASK 1: LOAD DATASET
# ==================================================

import pandas as pd
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 60)
print("NIFTY 50 FEATURE ENGINEERING")
print("=" * 60)

# Locate project directory
project_folder = Path(__file__).resolve().parents[1]

# Locate raw dataset
data_file = project_folder / "data" / "raw" / "nifty50_historical_data.csv"

# Load raw dataset
data = pd.read_csv(data_file)

# Remove extra header rows from Yahoo Finance CSV
data = data.iloc[3:].reset_index(drop=True)

# Rename Price column to Date
data = data.rename(columns={"Price": "Date"})

# Display dataset information
print("\nDataset Loaded Successfully!")

print("\nDataset Shape:")
print(data.shape)

print("\nFirst 5 Rows:")
print(data.head())

print("\nColumn Names:")
print(data.columns.tolist())

print("\nData Types:")
print(data.dtypes)

print("\n" + "=" * 60)
print("TASK 1 COMPLETED")
print("=" * 60)

# ==================================================
# TASK 2: CLEAN AND PREPARE DATASET
# ==================================================

print("\n" + "=" * 60)
print("DATA CLEANING AND PREPARATION")
print("=" * 60)

# Convert Date column into datetime format
data["Date"] = pd.to_datetime(data["Date"], errors="coerce")

# Convert numerical columns into numeric format
numeric_columns = [
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume"
]

for column in numeric_columns:
    if column in data.columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

# Remove rows with invalid dates
data = data.dropna(subset=["Date"])

# Sort data chronologically
data = data.sort_values("Date").reset_index(drop=True)

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Check duplicate rows
print("\nDuplicate Rows:")
print(data.duplicated().sum())

# Check duplicate dates
print("\nDuplicate Dates:")
print(data["Date"].duplicated().sum())

# Check date order
print("\nChronological Order:")
print(data["Date"].is_monotonic_increasing)

# Display dataset shape
print("\nFinal Dataset Shape:")
print(data.shape)

print("\nFirst 5 Rows After Cleaning:")
print(data.head())

print("\n" + "=" * 60)
print("TASK 2 COMPLETED")
print("=" * 60)

# ==================================================
# TASK 3: CREATE DAILY RETURNS
# ==================================================

print("\n" + "=" * 60)
print("DAILY RETURNS FEATURE")
print("=" * 60)

# Calculate daily percentage returns
data["Daily_Return"] = data["Close"].pct_change() * 100

# Display results
print("\nFirst 10 Daily Returns:")
print(data[["Date", "Close", "Daily_Return"]].head(10))

# Statistical summary
print("\nDaily Return Statistics:")
print(data["Daily_Return"].describe())

# Check missing values
print("\nMissing Daily Returns:")
print(data["Daily_Return"].isnull().sum())

print("\n" + "=" * 60)
print("TASK 3 COMPLETED")
print("=" * 60)


# ============================================================
# TASK 4: CREATE LAG FEATURES
# ============================================================

print("\n" + "=" * 60)
print("LAG FEATURES")
print("=" * 60)

# Create previous trading day return features
data["Lag_1"] = data["Daily_Return"].shift(1)
data["Lag_2"] = data["Daily_Return"].shift(2)
data["Lag_3"] = data["Daily_Return"].shift(3)
data["Lag_5"] = data["Daily_Return"].shift(5)
data["Lag_10"] = data["Daily_Return"].shift(10)

# Display first 15 observations
print("\nFirst 15 rows of Lag Features:")

print(
    data[
        ["Date", "Daily_Return", "Lag_1", "Lag_2", "Lag_3", "Lag_5", "Lag_10"]
    ].head(15)
)

# Check missing values in lag features
print("\nMissing Values in Lag Features:")

print(
    data[
        ["Lag_1", "Lag_2", "Lag_3", "Lag_5", "Lag_10"]
    ].isnull().sum()
)

print("\n" + "=" * 60)
print("TASK 4 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 5: CREATE MOVING AVERAGE FEATURES
# ============================================================

print("\n" + "=" * 60)
print("MOVING AVERAGE FEATURES")
print("=" * 60)

# Calculate moving averages of closing prices
data["MA_5"] = data["Close"].rolling(window=5).mean()
data["MA_10"] = data["Close"].rolling(window=10).mean()
data["MA_20"] = data["Close"].rolling(window=20).mean()
data["MA_50"] = data["Close"].rolling(window=50).mean()

# Display first 60 observations
print("\nMoving Average Features:")

print(
    data[
        ["Date", "Close", "MA_5", "MA_10", "MA_20", "MA_50"]
    ].head(60)
)

# Check missing values
print("\nMissing Values in Moving Average Features:")

print(
    data[
        ["MA_5", "MA_10", "MA_20", "MA_50"]
    ].isnull().sum()
)

print("\n" + "=" * 60)
print("TASK 5 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 6: CREATE EXPONENTIAL MOVING AVERAGE FEATURES
# ============================================================

print("\n" + "=" * 60)
print("EXPONENTIAL MOVING AVERAGE FEATURES")
print("=" * 60)

# Calculate Exponential Moving Averages
data["EMA_12"] = data["Close"].ewm(span=12, adjust=False).mean()
data["EMA_26"] = data["Close"].ewm(span=26, adjust=False).mean()

# Display first 30 observations
print("\nEMA Features:")

print(
    data[
        ["Date", "Close", "EMA_12", "EMA_26"]
    ].head(30)
)

# Check missing values
print("\nMissing Values in EMA Features:")

print(
    data[
        ["EMA_12", "EMA_26"]
    ].isnull().sum()
)

print("\n" + "=" * 60)
print("TASK 6 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 7: CREATE TECHNICAL INDICATORS
# ============================================================

print("\n" + "=" * 60)
print("TECHNICAL INDICATORS")
print("=" * 60)

# ------------------------------------------------------------
# 1. RSI - Relative Strength Index
# ------------------------------------------------------------

delta = data["Close"].diff()

gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

average_gain = gain.rolling(window=14).mean()
average_loss = loss.rolling(window=14).mean()

RS = average_gain / average_loss

data["RSI_14"] = 100 - (100 / (1 + RS))


# ------------------------------------------------------------
# 2. MACD - Moving Average Convergence Divergence
# ------------------------------------------------------------

EMA_12 = data["Close"].ewm(span=12, adjust=False).mean()
EMA_26 = data["Close"].ewm(span=26, adjust=False).mean()

data["MACD"] = EMA_12 - EMA_26

data["MACD_Signal"] = data["MACD"].ewm(
    span=9,
    adjust=False
).mean()

data["MACD_Histogram"] = data["MACD"] - data["MACD_Signal"]


# ------------------------------------------------------------
# 3. Bollinger Bands
# ------------------------------------------------------------

data["BB_Middle"] = data["Close"].rolling(window=20).mean()

data["BB_Std"] = data["Close"].rolling(window=20).std()

data["BB_Upper"] = data["BB_Middle"] + (2 * data["BB_Std"])

data["BB_Lower"] = data["BB_Middle"] - (2 * data["BB_Std"])


# ------------------------------------------------------------
# DISPLAY TECHNICAL INDICATORS
# ------------------------------------------------------------

print("\nFirst 15 rows of Technical Indicators:")

print(
    data[
        [
            "Date",
            "Close",
            "RSI_14",
            "MACD",
            "MACD_Signal",
            "MACD_Histogram",
            "BB_Upper",
            "BB_Middle",
            "BB_Lower"
        ]
    ].head(15)
)


# ------------------------------------------------------------
# CHECK MISSING VALUES
# ------------------------------------------------------------

print("\nMissing Values in Technical Indicators:")

print(
    data[
        [
            "RSI_14",
            "MACD",
            "MACD_Signal",
            "MACD_Histogram",
            "BB_Upper",
            "BB_Middle",
            "BB_Lower"
        ]
    ].isnull().sum()
)


print("\n" + "=" * 60)
print("TASK 7 COMPLETED")
print("=" * 60)
# ============================================================
# TASK 8: CREATE VOLATILITY FEATURES
# ============================================================

print("\n" + "=" * 60)
print("VOLATILITY FEATURES")
print("=" * 60)

# ------------------------------------------------------------
# 1. DAILY VOLATILITY
# ------------------------------------------------------------

data["Daily_Volatility"] = data["Daily_Return"].abs()


# ------------------------------------------------------------
# 2. 20-DAY ROLLING VOLATILITY
# ------------------------------------------------------------

data["Rolling_Volatility_20"] = (
    data["Daily_Return"]
    .rolling(window=20)
    .std()
)


# ------------------------------------------------------------
# 3. ANNUALIZED VOLATILITY
# ------------------------------------------------------------

data["Annualized_Volatility"] = (
    data["Rolling_Volatility_20"] * (252 ** 0.5)
)


# ------------------------------------------------------------
# DISPLAY FIRST 30 OBSERVATIONS
# ------------------------------------------------------------

print("\nFirst 30 rows of Volatility Features:")

print(
    data[
        [
            "Date",
            "Daily_Return",
            "Daily_Volatility",
            "Rolling_Volatility_20",
            "Annualized_Volatility"
        ]
    ].head(30)
)


# ------------------------------------------------------------
# CHECK MISSING VALUES
# ------------------------------------------------------------

print("\nMissing Values in Volatility Features:")

print(
    data[
        [
            "Daily_Volatility",
            "Rolling_Volatility_20",
            "Annualized_Volatility"
        ]
    ].isnull().sum()
)


# ------------------------------------------------------------
# SUMMARY STATISTICS
# ------------------------------------------------------------

print("\nVolatility Feature Statistics:")

print(
    data[
        [
            "Daily_Volatility",
            "Rolling_Volatility_20",
            "Annualized_Volatility"
        ]
    ].describe()
)


print("\n" + "=" * 60)
print("TASK 8 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 9: CREATE CUMULATIVE RETURNS FEATURE
# ============================================================

print("\n" + "=" * 60)
print("CUMULATIVE RETURNS")
print("=" * 60)

# Calculate cumulative returns by compounding daily returns
data["Cumulative_Return"] = (
    (1 + data["Daily_Return"] / 100).cumprod() - 1
) * 100

# Calculate cumulative investment value
data["Cumulative_Wealth"] = (
    1 + data["Cumulative_Return"] / 100
)

# Display first 15 observations
print("\nFirst 15 rows of Cumulative Returns:")

print(
    data[
        ["Date", "Close", "Daily_Return", "Cumulative_Return", "Cumulative_Wealth"]
    ].head(15)
)

# Display cumulative return statistics
print("\nCumulative Return Statistics:")

print(data["Cumulative_Return"].describe())

# Display final cumulative return
final_return = data["Cumulative_Return"].iloc[-1]

print(f"\nFinal Cumulative Return: {final_return:.2f}%")

# Display final investment value
initial_investment = 100000

final_investment = initial_investment * data["Cumulative_Wealth"].iloc[-1]

print(f"Initial Investment: ₹{initial_investment:,.2f}")
print(f"Final Investment Value: ₹{final_investment:,.2f}")

print("\n" + "=" * 60)
print("TASK 9 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 10: MAXIMUM DRAWDOWN ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("MAXIMUM DRAWDOWN ANALYSIS")
print("=" * 60)

# Calculate running peak of cumulative wealth
data["Running_Peak"] = data["Cumulative_Wealth"].cummax()

# Calculate drawdown percentage
data["Drawdown"] = (
    (data["Cumulative_Wealth"] / data["Running_Peak"]) - 1
) * 100

# Display first 15 observations
print("\nFirst 15 Rows of Drawdown Analysis:")

print(
    data[
        ["Date", "Cumulative_Wealth", "Running_Peak", "Drawdown"]
    ].head(15)
)

# Calculate Maximum Drawdown
maximum_drawdown = data["Drawdown"].min()

print(f"\nMaximum Drawdown: {maximum_drawdown:.2f}%")

# Find the date of maximum drawdown
max_drawdown_date = data.loc[data["Drawdown"].idxmin(), "Date"]

print(f"Maximum Drawdown Date: {max_drawdown_date}")

# Summary statistics
print("\nDrawdown Statistics:")

print(data["Drawdown"].describe())

print("\n" + "=" * 60)
print("TASK 10 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 11: ROLLING SHARPE RATIO
# ============================================================

print("\n" + "=" * 60)
print("ROLLING SHARPE RATIO")
print("=" * 60)

# Calculate 20-day rolling mean of daily returns
data["Rolling_Mean_Return_20"] = (
    data["Daily_Return"].rolling(window=20).mean()
)

# Calculate 20-day rolling standard deviation
data["Rolling_Std_Return_20"] = (
    data["Daily_Return"].rolling(window=20).std()
)

# Calculate rolling Sharpe Ratio
# Assuming risk-free rate = 0
data["Rolling_Sharpe_20"] = (
    data["Rolling_Mean_Return_20"]
    / data["Rolling_Std_Return_20"]
)

# Display first 30 observations
print("\nFirst 30 Rows of Rolling Sharpe Ratio:")

print(
    data[
        [
            "Date",
            "Daily_Return",
            "Rolling_Mean_Return_20",
            "Rolling_Std_Return_20",
            "Rolling_Sharpe_20"
        ]
    ].head(30)
)

# Check missing values
print("\nMissing Values in Rolling Sharpe Features:")

print(
    data[
        [
            "Rolling_Mean_Return_20",
            "Rolling_Std_Return_20",
            "Rolling_Sharpe_20"
        ]
    ].isnull().sum()
)

# Summary statistics
print("\nRolling Sharpe Ratio Statistics:")

print(data["Rolling_Sharpe_20"].describe())

print("\n" + "=" * 60)
print("TASK 11 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 12: ANNUAL RETURNS ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("ANNUAL RETURNS ANALYSIS")
print("=" * 60)

# Extract year from Date column
data["Year"] = data["Date"].dt.year

# Calculate year-end closing prices
annual_closing_prices = (
    data.groupby("Year")["Close"]
    .last()
)

# Calculate standard calendar-year returns
annual_returns = annual_closing_prices.pct_change() * 100

# Convert into DataFrame
annual_returns = annual_returns.to_frame(name="Annual_Return")

# Remove first year because previous year's closing price
# is not available in the dataset
annual_returns = annual_returns.dropna()

# Display annual returns
print("\nAnnual Returns:")

print(
    annual_returns.round(2)
)

# Summary statistics of annual returns
print("\nAnnual Return Statistics:")

print(annual_returns["Annual_Return"].describe())

# Identify best-performing year
best_year = annual_returns["Annual_Return"].idxmax()

best_return = annual_returns["Annual_Return"].max()

print(f"\nBest Performing Year: {best_year}")
print(f"Best Annual Return: {best_return:.2f}%")

# Identify worst-performing year
worst_year = annual_returns["Annual_Return"].idxmin()

worst_return = annual_returns["Annual_Return"].min()

print(f"\nWorst Performing Year: {worst_year}")
print(f"Worst Annual Return: {worst_return:.2f}%")

print("\n" + "=" * 60)
print("TASK 12 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 13: MONTHLY RETURNS ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("MONTHLY RETURNS ANALYSIS")
print("=" * 60)

# Create Year and Month columns
data["Year"] = data["Date"].dt.year
data["Month"] = data["Date"].dt.month

# Calculate monthly returns
monthly_returns = (
    data.groupby(["Year", "Month"])["Close"]
    .agg(["first", "last"])
    .reset_index()
)

monthly_returns["Monthly_Return"] = (
    (monthly_returns["last"] / monthly_returns["first"]) - 1
) * 100

# Display first 15 observations
print("\nFirst 15 Monthly Returns:")

print(
    monthly_returns[
        ["Year", "Month", "first", "last", "Monthly_Return"]
    ].head(15)
)

# Summary statistics
print("\nMonthly Return Statistics:")

print(monthly_returns["Monthly_Return"].describe())

# Identify best and worst months
best_month = monthly_returns["Monthly_Return"].idxmax()
worst_month = monthly_returns["Monthly_Return"].idxmin()

print("\nBest Performing Month:")
print(monthly_returns.loc[best_month])

print("\nWorst Performing Month:")
print(monthly_returns.loc[worst_month])

print("\n" + "=" * 60)
print("TASK 13 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 14: MONTHLY RETURNS VISUALIZATION
# ============================================================

print("\n" + "=" * 60)
print("MONTHLY RETURNS VISUALIZATION")
print("=" * 60)

# Create a figure
plt.figure(figsize=(14, 6))

# Plot monthly returns
plt.plot(
    monthly_returns["Year"].astype(str) + "-" +
    monthly_returns["Month"].astype(str).str.zfill(2),
    monthly_returns["Monthly_Return"],
    label="Monthly Returns",
    linestyle="-"
)

# Add zero-return reference line
plt.axhline(
    y=0,
    linestyle="--",
    linewidth=1
)

# Chart title and labels
plt.title("NIFTY 50 Monthly Returns (2016–2025) FE")
plt.xlabel("Month")
plt.ylabel("Monthly Return (%)")

# Rotate X-axis labels
plt.xticks(rotation=90)

# Improve layout
plt.tight_layout()

from pathlib import Path

# Project paths
project_folder = Path(__file__).resolve().parents[1]

figures_folder = project_folder / "outputs" / "figures"

# Create figures folder if it doesn't exist
figures_folder.mkdir(parents=True, exist_ok=True)

# Save chart with FE suffix
file_path = figures_folder / "nifty50_monthly_returns_FE.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

plt.show()

print(f"Chart saved: {file_path}")

print("\n" + "=" * 60)
print("TASK 14 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 15: MONTHLY RETURN DISTRIBUTION ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("MONTHLY RETURN DISTRIBUTION ANALYSIS")
print("=" * 60)

# Create figure
plt.figure(figsize=(10, 6))

# Plot monthly return distribution
sns.histplot(
    monthly_returns["Monthly_Return"],
    bins=30,
    kde=True
)

# Add zero-return reference line
plt.axvline(
    x=0,
    linestyle="--",
    linewidth=1
)

# Chart title and labels
plt.title("NIFTY 50 Monthly Return Distribution (2016–2025 FE")
plt.xlabel("Monthly Return (%)")
plt.ylabel("Frequency")

# Improve layout
plt.tight_layout()

# Save chart
file_path = figures_folder / "nifty50_monthly_return_distribution_FE.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

# Display chart
plt.show()

print(f"Chart saved: {file_path}")

print("\n" + "=" * 60)
print("TASK 15 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 16: MONTHLY SEASONALITY ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("MONTHLY SEASONALITY ANALYSIS")
print("=" * 60)

# Calculate average return for each calendar month
monthly_seasonality = (
    monthly_returns
    .groupby("Month")["Monthly_Return"]
    .mean()
)

# Display average return by month
print("\nAverage Monthly Returns by Calendar Month:")
print(monthly_seasonality.round(2))

# Identify the best and worst calendar months
best_month = monthly_seasonality.idxmax()
worst_month = monthly_seasonality.idxmin()

print(f"\nBest Calendar Month: {best_month}")
print(f"Average Return: {monthly_seasonality.max():.2f}%")

print(f"\nWorst Calendar Month: {worst_month}")
print(f"Average Return: {monthly_seasonality.min():.2f}%")

print("\n" + "=" * 60)
print("TASK 16 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 17: MONTHLY SEASONALITY VISUALIZATION
# ============================================================

print("\n" + "=" * 60)
print("MONTHLY SEASONALITY VISUALIZATION")
print("=" * 60)

# Create figure
plt.figure(figsize=(12, 6))

# Plot average monthly returns
plt.bar(
    monthly_seasonality.index,
    monthly_seasonality.values
)

# Add zero reference line
plt.axhline(
    y=0,
    linestyle="--",
    linewidth=1
)

# Add title and labels
plt.title("NIFTY 50 Average Monthly Returns (2016–2025)FE")
plt.xlabel("Calendar Month")
plt.ylabel("Average Monthly Return (%)")

# Set month labels
plt.xticks(
    range(1, 13),
    [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
    ]
)

# Improve layout
plt.tight_layout()

# Save chart
file_path = figures_folder / "nifty50_monthly_seasonality_FE.png"

plt.savefig(
    file_path,
    dpi=300,
    bbox_inches="tight"
)

# Display chart
plt.show()

print(f"Chart saved: {file_path}")

print("\n" + "=" * 60)
print("TASK 17 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 18: YEAR-OVER-YEAR RETURN VISUALIZATION
# ============================================================

print("\n" + "=" * 60)
print("YEAR-OVER-YEAR RETURN VISUALIZATION")
print("=" * 60)

# Create figure
plt.figure(figsize=(12, 6))

# Plot annual returns
plt.bar(
    annual_returns.index.astype(str),
    annual_returns["Annual_Return"]
)

# Add zero-return reference line
plt.axhline(
    y=0,
    linestyle="--",
    linewidth=1
)

# Chart title and labels
plt.title("NIFTY 50 Annual Returns (2016–2025)")
plt.xlabel("Year")
plt.ylabel("Annual Return (%)")

# Improve layout
plt.tight_layout()

# Save chart
file_path = figures_folder / "nifty50_annual_returns_FE.png"

plt.savefig(
    file_path,
    dpi=300,
    bbox_inches="tight"
)

# Display chart
plt.show()

print(f"Chart saved: {file_path}")

print("\n" + "=" * 60)
print("TASK 18 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 19: YEARLY VOLATILITY ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("YEARLY VOLATILITY ANALYSIS")
print("=" * 60)

# Calculate daily returns if not already available
data["Daily_Return"] = data["Close"].pct_change() * 100

# Create Year column
data["Year"] = data["Date"].dt.year

# Calculate yearly volatility
yearly_volatility = (
    data.groupby("Year")["Daily_Return"]
    .std()
    .reset_index()
)

# Annualize daily volatility
yearly_volatility["Annualized_Volatility"] = (
    yearly_volatility["Daily_Return"] * (252 ** 0.5)
)

# Display results
print("\nYearly Volatility:")
print(
    yearly_volatility[
        ["Year", "Daily_Return", "Annualized_Volatility"]
    ].round(2)
)

# Identify highest volatility year
highest_volatility_year = yearly_volatility[
    "Annualized_Volatility"
].idxmax()

# Identify lowest volatility year
lowest_volatility_year = yearly_volatility[
    "Annualized_Volatility"
].idxmin()

print("\nHighest Volatility Year:")
print(
    yearly_volatility.loc[
        highest_volatility_year,
        ["Year", "Annualized_Volatility"]
    ]
)

print("\nLowest Volatility Year:")
print(
    yearly_volatility.loc[
        lowest_volatility_year,
        ["Year", "Annualized_Volatility"]
    ]
)

print("\n" + "=" * 60)
print("TASK 19 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 20: YEARLY VOLATILITY VISUALIZATION
# ============================================================

print("\n" + "=" * 60)
print("YEARLY VOLATILITY VISUALIZATION")
print("=" * 60)

# Create figure
plt.figure(figsize=(12, 6))

# Plot yearly annualized volatility
plt.bar(
    yearly_volatility["Year"].astype(str),
    yearly_volatility["Annualized_Volatility"]
)

# Chart title and labels
plt.title("NIFTY 50 Annualized Volatility by Year (2016-2025) FE")
plt.xlabel("Year")
plt.ylabel("Annualized Volatility (%)")

# Improve layout
plt.tight_layout()

# Save chart
file_path = figures_folder / "nifty50_yearly_volatility_FE.png"

plt.savefig(
    file_path,
    dpi=300,
    bbox_inches="tight"
)

# Display chart
plt.show()

print(f"Chart saved: {file_path}")

print("\n" + "=" * 60)
print("TASK 20 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 21: RISK-ADJUSTED PERFORMANCE ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("RISK-ADJUSTED PERFORMANCE ANALYSIS")
print("=" * 60)

# Calculate average annual return
average_annual_return = annual_returns["Annual_Return"].mean()

# Calculate average annualized volatility
average_annual_volatility = yearly_volatility["Annualized_Volatility"].mean()

# Assumed annual risk-free rate (3%)
risk_free_rate = 3

# Calculate Sharpe Ratio
sharpe_ratio = (
    average_annual_return - risk_free_rate
) / average_annual_volatility

# Display results
print(f"Average Annual Return: {average_annual_return:.2f}%")

print(
    f"Average Annualized Volatility: "
    f"{average_annual_volatility:.2f}%"
)

print(f"Risk-Free Rate: {risk_free_rate:.2f}%")

print(f"Sharpe Ratio: {sharpe_ratio:.4f}")

# Interpretation
print("\nSharpe Ratio Interpretation:")

if sharpe_ratio > 1:
    print("Good risk-adjusted performance.")
elif sharpe_ratio > 0:
    print("Positive risk-adjusted performance.")
else:
    print("Poor risk-adjusted performance.")

print("\n" + "=" * 60)
print("TASK 21 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 22: RISK-ADJUSTED PERFORMANCE VISUALIZATION
# ============================================================

print("\n" + "=" * 60)
print("RISK-ADJUSTED PERFORMANCE VISUALIZATION")
print("=" * 60)

metrics = [
    average_annual_return,
    average_annual_volatility,
    risk_free_rate
]

metric_names = [
    "Average Annual Return",
    "Annualized Volatility",
    "Risk-Free Rate"
]

plt.figure(figsize=(10, 6))

plt.bar(metric_names, metrics)

plt.title("NIFTY 50 Performance Metrics (2016-2025)")
plt.ylabel("Percentage (%)")
plt.xticks(rotation=15)

plt.tight_layout()

file_path = figures_folder / "nifty50_risk_metrics_FE.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

plt.show()

print(f"Chart saved: {file_path}")

print("\n" + "=" * 60)
print("TASK 22 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 23: FEATURE ENGINEERING SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("FEATURE ENGINEERING SUMMARY")
print("=" * 60)

print("\nTotal Rows:", data.shape[0])
print("Total Columns:", data.shape[1])

print("\nAll Columns in Dataset:")
for column in data.columns:
    print("-", column)

print("\nFeature Categories:")
print("- Lag Features")
print("- Moving Average Features")
print("- Exponential Moving Average Features")
print("- Technical Indicators")
print("- Volatility Features")
print("- Cumulative Return Features")
print("- Drawdown Features")
print("- Rolling Sharpe Ratio")
print("- Calendar Features")

print("\nMissing Values After Feature Engineering:")
print(data.isnull().sum())

print("\nDataset Shape After Feature Engineering:")
print(data.shape)

print("\n" + "=" * 60)
print("TASK 23 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 24: SAVE FEATURE-ENGINEERED DATASET
# ============================================================

print("\n" + "=" * 60)
print("SAVING FEATURE-ENGINEERED DATASET")
print("=" * 60)

processed_folder = project_folder / "data" / "processed"

processed_folder.mkdir(parents=True, exist_ok=True)

output_file = processed_folder / "nifty50_feature_engineered.csv"

data.to_csv(output_file, index=False)

print("\nDataset saved successfully!")
print(f"File location: {output_file}")

print("\nDataset Shape:", data.shape)

print("\n" + "=" * 60)
print("TASK 24 COMPLETED")
print("=" * 60)