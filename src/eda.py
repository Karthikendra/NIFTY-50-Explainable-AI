# ==========================================
# NIFTY 50 Explainable AI Project
# Exploratory Data Analysis (EDA)
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load raw dataset
data = pd.read_csv("data/raw/nifty50_historical_data.csv")

print("Raw dataset loaded successfully!")

# ==========================================
# STEP 1: Remove unnecessary header rows
# ==========================================

data = data.iloc[3:].reset_index(drop=True)

# Rename first column to Date
data.rename(columns={"Price": "Date"}, inplace=True)

# ==========================================
# STEP 2: Convert Date column
# ==========================================

data["Date"] = pd.to_datetime(data["Date"], errors="coerce")

# ==========================================
# STEP 3: Convert numerical columns
# ==========================================

numeric_columns = [
    "Adj Close",
    "Close",
    "High",
    "Low",
    "Open",
    "Volume"
]

for column in numeric_columns:
    data[column] = pd.to_numeric(data[column], errors="coerce")

# ==========================================
# STEP 4: Remove invalid rows
# ==========================================

data = data.dropna(subset=["Date"])

# ==========================================
# STEP 5: Display cleaned dataset
# ==========================================

print("\nCleaned dataset loaded successfully!")

print("\nFirst 10 rows:")
print(data.head(10))

print("\nLast 10 rows:")
print(data.tail(10))

print("\nDataset Shape:")
print(data.shape)

print("\nColumn Names:")
print(data.columns)

print("\nData Types:")
print(data.dtypes)

print("\nDataset Information:")
data.info()

# Check missing values

print("\nMissing Values:")
print(data.isnull().sum())

# Check for duplicates records

print("\nDuplicate Records:")
print(data.duplicated().sum())

# Descriptive statistics

print("\nDescriptive Statistics:")
print(data.describe())

print("\nNumerical Descriptive Statistics:")
print(data.describe().select_dtypes(include="number"))


# ==========================================
# STEP 6: NIFTY 50 Historical Closing Price
# ==========================================

# STEP 6: NIFTY 50 Historical Closing Price

plt.figure(figsize=(14, 7))

plt.plot(data["Date"], data["Close"])

plt.title("NIFTY 50 Historical Closing Price (2016-2025)")
plt.xlabel("Date")
plt.ylabel("Closing Price")

plt.grid(True)

plt.tight_layout()

# Save graph
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

figures_folder = project_root / "outputs" / "figures"
figures_folder.mkdir(parents=True, exist_ok=True)

file_path = figures_folder / "nifty50_closing_price.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

# Display graph
plt.show()

print("Graph saved successfully!")
print(f"File location: {file_path}")

# ==========================================
# STEP 7: DATA QUALITY CHECKS
# ==========================================

# Check date column
print("\nDate Column Information:")
print(data["Date"].dtype)

# Check earliest and latest dates
print("\nDate Range:")
print("Start Date:", data["Date"].min())
print("End Date:", data["Date"].max())

# Check whether data is sorted chronologically
print("\nIs data sorted by date?")
print(data["Date"].is_monotonic_increasing)

# ==========================================
# STEP 8: CHECK DUPLICATE DATES
# ==========================================

print("\nDuplicate Dates:")

duplicate_dates = data["Date"].duplicated().sum()

print("Number of duplicate dates:", duplicate_dates)

# ==========================================
# STEP 9: CHECK OHLC PRICE CONSISTENCY
# ==========================================

print("\nOHLC Consistency Check:")

# Check whether High is greater than or equal to Open and Close
invalid_high = data[
    (data["High"] < data["Open"]) |
    (data["High"] < data["Close"])
]

# Check whether Low is less than or equal to Open and Close
invalid_low = data[
    (data["Low"] > data["Open"]) |
    (data["Low"] > data["Close"])
]

print("Invalid High records:", len(invalid_high))
print("Invalid Low records:", len(invalid_low))

# Display invalid records if any exist
if len(invalid_high) > 0:
    print("\nRecords with Invalid High:")
    print(invalid_high)

if len(invalid_low) > 0:
    print("\nRecords with Invalid Low:")
    print(invalid_low)

# ==========================================
# STEP 10: OUTLIER DETECTION USING IQR
# ==========================================

print("\nOUTLIER DETECTION")

# Select numerical columns
numerical_columns = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]

# Calculate outliers using IQR
for column in numerical_columns:

    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = data[
        (data[column] < lower_bound) |
        (data[column] > upper_bound)
    ]

    print(f"\nColumn: {column}")
    print(f"Q1: {Q1}")
    print(f"Q3: {Q3}")
    print(f"IQR: {IQR}")
    print(f"Lower Bound: {lower_bound}")
    print(f"Upper Bound: {upper_bound}")
    print(f"Number of Outliers: {len(outliers)}")

# ==========================================
# STEP 11: INVESTIGATE VOLUME OUTLIERS
# ==========================================

print("\nVOLUME OUTLIER INVESTIGATION")

Q1 = data["Volume"].quantile(0.25)
Q3 = data["Volume"].quantile(0.75)

IQR = Q3 - Q1

upper_bound = Q3 + 1.5 * IQR

volume_outliers = data[data["Volume"] > upper_bound]

print("\nUpper Volume Bound:")
print(upper_bound)

print("\nNumber of High Volume Outliers:")
print(len(volume_outliers))

print("\nTop 10 Highest Volume Days:")
print(
    volume_outliers
    .sort_values("Volume", ascending=False)
    [["Date", "Close", "Volume"]]
    .head(10)
)

### The IQF method identified 156 high-volume observations exceeding the upper threshold of 676,350. Futher investigation of highest-volume days revealed
### that several observations occurred during March 2020, a period of significant market volatility. These values may reflect genuine increases in trading activity
### during ususal market conditions. Therefore, the observations were retained, as removing them could eliminate important market information.

# ==========================================
# STEP 12: TRADING VOLUME VISUALIZATION
# ==========================================

print("\nCreating Trading Volume Chart...")

plt.figure(figsize=(14, 7))

plt.plot(data["Date"], data["Volume"])

plt.title("NIFTY 50 Trading Volume (2016–2025)")
plt.xlabel("Date")
plt.ylabel("Trading Volume")

plt.grid(True)
plt.tight_layout()

# Save the graph
file_path = figures_folder / "nifty50_trading_volume.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

plt.show()

print("Trading volume graph saved successfully!")
print(f"File location: {file_path}")

# ==========================================
# STEP 13: TRADING VOLUME DISTRIBUTION
# ==========================================

print("\nCreating Trading Volume Distribution...")

# Histogram
plt.figure(figsize=(12, 6))

plt.hist(data["Volume"], bins=50)

plt.title("Distribution of NIFTY 50 Trading Volume (2016–2025)")
plt.xlabel("Trading Volume")
plt.ylabel("Frequency")
plt.grid(True)

plt.tight_layout()

# Save the graph
file_path = figures_folder / "nifty50_volume_distribution.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

plt.show()

print("Volume distribution graph saved successfully!")
print(f"File location: {file_path}")

# ==========================================
# STEP 14: TRADING VOLUME BOXPLOT
# ==========================================

print("\nCreating Trading Volume Boxplot...")

plt.figure(figsize=(12, 6))

plt.boxplot(data["Volume"], vert=False)

plt.title("NIFTY 50 Trading Volume Outliers (2016–2025)")
plt.xlabel("Trading Volume")
plt.grid(True)

plt.tight_layout()

# Save graph
file_path = figures_folder / "nifty50_volume_boxplot.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

plt.show()

print("Volume boxplot saved successfully!")
print(f"File location: {file_path}")

# ==========================================
# STEP 15: HIGH VOLUME OUTLIER ANALYSIS
# ==========================================

print("\nHIGH VOLUME OUTLIER ANALYSIS")

# Calculate IQR threshold
Q1 = data["Volume"].quantile(0.25)
Q3 = data["Volume"].quantile(0.75)

IQR = Q3 - Q1

upper_bound = Q3 + 1.5 * IQR

# Identify high-volume observations
volume_outliers = data[data["Volume"] > upper_bound]

# Display summary
print("\nTotal High Volume Outliers:")
print(len(volume_outliers))

print("\nPercentage of Dataset:")
print((len(volume_outliers) / len(data)) * 100)

print("\nFirst 10 High Volume Outlier Records:")

print(
    volume_outliers[
        ["Date", "Open", "High", "Low", "Close", "Volume"]
    ].head(10)
)

print("\nTop 10 Highest Volume Observations:")

print(
    volume_outliers
    .sort_values("Volume", ascending=False)
    [["Date", "Close", "Volume"]]
    .head(10)
)

### EDA findings 
### The Interquartile Range (IQR) method identified 156 high-volume observations, representing approximately 6.33% of the dataset. 
### The observations exceeded the upper volume threshold of 676,350. 
### Several extreme-volume observations occurred during March 2020, a period of significant market volatility. 
### These observations were retained because they may represent genuine market activity rather than data errors.

# ==========================================
# STEP 16: TRADING VOLUME VS CLOSING PRICE
# ==========================================

print("\nCreating Trading Volume vs Closing Price Scatter Plot...")

plt.figure(figsize=(12, 7))

plt.scatter(
    data["Volume"],
    data["Close"],
    alpha=0.5
)

plt.title("NIFTY 50 Trading Volume vs Closing Price (2016–2025)")
plt.xlabel("Trading Volume")
plt.ylabel("Closing Price")

plt.grid(True)
plt.tight_layout()

# Save graph
file_path = figures_folder / "nifty50_volume_vs_close.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

plt.show()

print("Scatter plot saved successfully!")
print(f"File location: {file_path}")

# ==========================================
# STEP 17: CORRELATION ANALYSIS
# ==========================================

print("\nCORRELATION ANALYSIS")

correlation_matrix = data[
    ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
].corr()

print("\nCorrelation Matrix:")
print(correlation_matrix)

# Visualize correlation matrix
plt.figure(figsize=(10, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("NIFTY 50 Correlation Matrix (2016–2025)")
plt.tight_layout()

# Save graph
file_path = figures_folder / "nifty50_correlation_heatmap.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")
plt.show()

print("\nCorrelation heatmap saved successfully!")
print(f"File location: {file_path}")

### Correlation analysis findings
### The correlation analysis revealed a very strong positive relationship among the Open, High, Low, Close, and Adjusted Close price variables, 
### with correlation coefficients close to 1.00. This relationship is expected because these variables represent different measurements of the same underlying market price.
### Trading Volume exhibited a very weak negative correlation with price levels, with coefficients ranging approximately from -0.07 to -0.08. Therefore, 
### trading volume does not demonstrate a meaningful linear relationship with absolute price levels within this dataset.

# ==========================================
# STEP 18: DAILY RETURNS ANALYSIS
# ==========================================

print("\nDAILY RETURNS ANALYSIS")

# Calculate daily percentage returns
data["Daily_Return"] = data["Close"].pct_change() * 100

# Remove the first missing return
returns_data = data["Daily_Return"].dropna()

print("\nDaily Return Statistics:")
print(returns_data.describe())

print("\nMean Daily Return:")
print(returns_data.mean())

print("\nMedian Daily Return:")
print(returns_data.median())

print("\nDaily Return Standard Deviation:")
print(returns_data.std())

print("\nMaximum Daily Return:")
print(returns_data.max())

print("\nMinimum Daily Return:")
print(returns_data.min())

# ==========================================
# DAILY RETURNS VISUALIZATION
# ==========================================

print("\nCreating Daily Returns Chart...")

plt.figure(figsize=(14, 7))

plt.plot(
    data["Date"],
    data["Daily_Return"]
)

plt.title("NIFTY 50 Daily Returns (2016–2025)")
plt.xlabel("Date")
plt.ylabel("Daily Return (%)")

plt.grid(True)
plt.tight_layout()

# Save graph
file_path = figures_folder / "nifty50_daily_returns.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

plt.show()

print("\nDaily Returns graph saved successfully!")
print(f"File location: {file_path}")

###Daily Returns Report 
###The daily returns visualization indicates that most daily price movements are concentrated around zero, while a small number of extreme positive
###  and negative returns are observed. The dataset also exhibits volatility clustering, where periods of increased market volatility tend to occur together. 
### The most pronounced volatility is visible around 2020, reflecting an exceptional period of market uncertainty. These observations highlight the 
### importance of analyzing return distributions and risk measures rather than relying solely on absolute price levels.

# ==========================================
# STEP 19: DAILY RETURN DISTRIBUTION
# ==========================================

print("\nDAILY RETURN DISTRIBUTION")

plt.figure(figsize=(12, 7))

sns.histplot(
    returns_data,
    bins=100,
    kde=True
)

plt.title("Distribution of NIFTY 50 Daily Returns (2016–2025)")
plt.xlabel("Daily Return (%)")
plt.ylabel("Frequency")

plt.grid(True)
plt.tight_layout()

# Save graph
file_path = figures_folder / "nifty50_return_distribution.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")
plt.show()

print("\nReturn distribution graph saved successfully!")
print(f"File location: {file_path}")

### Daily Return Distribution findings
### The daily return distribution is highly concentrated around zero and exhibits a sharply peaked shape with extended tails. This indicates that while most
### daily market movements are relatively small, extreme positive and negative returns are also present. The distribution does not appear perfectly normal,
### suggesting that conventional normal-distribution assumptions may not fully capture the characteristics of NIFTY 50 returns. The observed pattern highlights 
### the importance of examining skewness, kurtosis, and volatility when analyzing financial time series.

# ==========================================
# STEP 20: SKEWNESS AND KURTOSIS
# ==========================================

print("\nSKEWNESS AND KURTOSIS ANALYSIS")

# Calculate skewness
skewness = returns_data.skew()

# Calculate kurtosis
kurtosis = returns_data.kurtosis()

print("\nSkewness:")
print(skewness)

print("\nKurtosis:")
print(kurtosis)

# Interpretation
print("\nInterpretation:")

if skewness > 0:
    print("The distribution is positively skewed.")
elif skewness < 0:
    print("The distribution is negatively skewed.")
else:
    print("The distribution is approximately symmetrical.")

if kurtosis > 0:
    print("The distribution has heavier tails than a normal distribution.")
elif kurtosis < 0:
    print("The distribution has lighter tails than a normal distribution.")
else:
    print("The distribution has kurtosis similar to a normal distribution.")

# ==========================================
# STEP 21: DAILY VOLATILITY ANALYSIS
# ==========================================

print("\n" + "=" * 50)
print("DAILY VOLATILITY ANALYSIS")
print("=" * 50)

# Calculate 20-day rolling volatility
data["Rolling_Volatility"] = (
    data["Daily_Return"].rolling(window=20).std()
)

# Calculate annualized volatility
data["Annualized_Volatility"] = (
    data["Rolling_Volatility"] * (252 ** 0.5)
)

# Display rolling volatility statistics
print("\n20-Day Rolling Volatility Statistics:")
print(data["Rolling_Volatility"].describe())

# Display annualized volatility statistics
print("\nAnnualized Volatility Statistics:")
print(data["Annualized_Volatility"].describe())

# ==========================================
# VOLATILITY VISUALIZATION
# ==========================================

print("\nCreating Daily Volatility Chart...")

plt.figure(figsize=(14, 7))

plt.plot(
    data["Date"],
    data["Rolling_Volatility"],
    label="20-Day Rolling Volatility"
)

plt.title("NIFTY 50 Daily Rolling Volatility (2016-2025)")
plt.xlabel("Date")
plt.ylabel("Volatility (%)")

plt.grid(True)
plt.legend()

plt.tight_layout()

# Save graph
file_path = figures_folder / "nifty50_rolling_volatility.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

plt.show()

print("\nDaily Volatility Chart saved successfully!")
print(f"File location: {file_path}")

# ==========================================
# STEP 22: CUMULATIVE RETURNS ANALYSIS
# ==========================================

print("\n" + "=" * 50)
print("CUMULATIVE RETURNS ANALYSIS")
print("=" * 50)

# Calculate cumulative returns
data["Cumulative_Return"] = (
    (1 + data["Daily_Return"] / 100).cumprod() - 1
) * 100

# Display cumulative return statistics
print("\nCumulative Return Statistics:")
print(data["Cumulative_Return"].describe())

# Calculate total cumulative return
total_return = data["Cumulative_Return"].iloc[-1]

print("\nTotal Cumulative Return (2016-2025):")
print(f"{total_return:.2f}%")

# ==========================================
# CUMULATIVE RETURNS VISUALIZATION
# ==========================================

print("\nCreating Cumulative Returns Chart...")

plt.figure(figsize=(14, 7))

plt.plot(
    data["Date"],
    data["Cumulative_Return"],
    label="Cumulative Return"
)

plt.title("NIFTY 50 Cumulative Returns (2016-2025)")
plt.xlabel("Date")
plt.ylabel("Cumulative Return (%)")

plt.grid(True)
plt.legend()

plt.tight_layout()

# Save graph
file_path = figures_folder / "nifty50_cumulative_returns.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

plt.show()

print("\nCumulative Returns Chart saved successfully!")
print(f"File location: {file_path}")

# ==========================================
# STEP 23: DRAWDOWN ANALYSIS
# ==========================================

print("\n" + "=" * 50)
print("DRAWDOWN ANALYSIS")
print("=" * 50)

# Calculate cumulative wealth
data["Cumulative_Wealth"] = (
    1 + data["Daily_Return"] / 100
).cumprod()

# Calculate running peak
data["Running_Peak"] = data["Cumulative_Wealth"].cummax()

# Calculate drawdown
data["Drawdown"] = (
    (data["Cumulative_Wealth"] / data["Running_Peak"]) - 1
) * 100

# Display drawdown statistics
print("\nDrawdown Statistics:")
print(data["Drawdown"].describe())

# Calculate Maximum Drawdown
maximum_drawdown = data["Drawdown"].min()

print(f"\nMaximum Drawdown: {maximum_drawdown:.2f}%")

# ==========================================
# DRAWDOWN VISUALIZATION
# ==========================================

print("\nCreating Drawdown Chart...")

plt.figure(figsize=(14, 7))

plt.plot(
    data["Date"],
    data["Drawdown"],
    label="Drawdown",
)

plt.title("NIFTY 50 Drawdown Analysis (2016-2025)")
plt.xlabel("Date")
plt.ylabel("Drawdown (%)")

plt.grid(True)
plt.legend()

plt.tight_layout()

# Save chart
file_path = figures_folder / "nifty50_drawdown.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

print(f"Drawdown chart saved: {file_path}")

plt.show()

### Drawdown Analysis Findings
###The drawdown analysis indicates that the NIFTY 50 experienced substantial market declines during the study period despite achieving positive long-term 
### cumulative returns. The maximum drawdown was approximately 38.44%, highlighting the importance of incorporating downside risk measures alongside return metrics 
### when evaluating financial market performance.

# ==========================================
# STEP 24: SHARPE RATIO ANALYSIS
# ==========================================

print("\n" + "=" * 50)
print("SHARPE RATIO ANALYSIS")
print("=" * 50)

# Calculate daily average return
daily_average_return = data["Daily_Return"].mean()

# Calculate daily standard deviation
daily_std = data["Daily_Return"].std()

# Assume risk-free rate is 0% for this initial analysis
risk_free_rate = 0

# Calculate annualized Sharpe Ratio
sharpe_ratio = (
    (daily_average_return - risk_free_rate)
    / daily_std
) * (252 ** 0.5)

print(f"\nDaily Average Return: {daily_average_return:.4f}%")
print(f"Daily Standard Deviation: {daily_std:.4f}%")
print(f"Risk-Free Rate: {risk_free_rate:.2f}%")
print(f"Annualized Sharpe Ratio: {sharpe_ratio:.4f}")

# ==========================================
# SHARPE RATIO INTERPRETATION
# ==========================================

print("\nSharpe Ratio Interpretation:")

if sharpe_ratio < 0:
    print("Negative Sharpe Ratio: Returns were below the assumed risk-free rate.")

elif sharpe_ratio < 1:
    print("Sharpe Ratio below 1: Relatively low risk-adjusted performance.")

elif sharpe_ratio < 2:
    print("Sharpe Ratio between 1 and 2: Good risk-adjusted performance.")

elif sharpe_ratio < 3:
    print("Sharpe Ratio between 2 and 3: Very good risk-adjusted performance.")

else:
    print("Sharpe Ratio above 3: Excellent risk-adjusted performance.")

# ==========================================
# STEP 25: MONTHLY RETURNS ANALYSIS
# ==========================================

print("\n" + "=" * 50)
print("MONTHLY RETURNS ANALYSIS")
print("=" * 50)

# Set Date as index temporarily
monthly_data = data.set_index("Date")

# Calculate monthly returns using month-end closing prices
monthly_returns = monthly_data["Close"].resample("ME").last().pct_change() * 100

# Remove missing values
monthly_returns = monthly_returns.dropna()

# Display monthly return statistics
print("\nMonthly Return Statistics:")
print(monthly_returns.describe())

# ==========================================
# BEST AND WORST MONTH
# ==========================================

best_month = monthly_returns.max()
worst_month = monthly_returns.min()

best_month_date = monthly_returns.idxmax()
worst_month_date = monthly_returns.idxmin()

print(f"\nBest Monthly Return: {best_month:.2f}%")
print(f"Best Month: {best_month_date.strftime('%B %Y')}")

print(f"\nWorst Monthly Return: {worst_month:.2f}%")
print(f"Worst Month: {worst_month_date.strftime('%B %Y')}")

# ==========================================
# POSITIVE AND NEGATIVE MONTHS
# ==========================================

positive_months = (monthly_returns > 0).sum()
negative_months = (monthly_returns < 0).sum()
neutral_months = (monthly_returns == 0).sum()

total_months = len(monthly_returns)

print("\nMonthly Performance Summary:")
print(f"Total Months: {total_months}")
print(f"Positive Months: {positive_months}")
print(f"Negative Months: {negative_months}")
print(f"Neutral Months: {neutral_months}")

positive_percentage = (positive_months / total_months) * 100

print(f"Positive Month Percentage: {positive_percentage:.2f}%")

# ==========================================
# MONTHLY RETURNS VISUALIZATION
# ==========================================

print("\nCreating Monthly Returns Chart...")

plt.figure(figsize=(14, 7))

plt.bar(
    monthly_returns.index,
    monthly_returns.values,
)

plt.title("NIFTY 50 Monthly Returns (2016-2025)")
plt.xlabel("Date")
plt.ylabel("Monthly Return (%)")

plt.grid(axis="y")
plt.tight_layout()

# Save chart
file_path = figures_folder / "nifty50_monthly_returns.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

print(f"Monthly Returns Chart saved: {file_path}")

plt.show()

# ==========================================
# MONTHLY RETURN DISTRIBUTION
# ==========================================

print("\nCreating Monthly Return Distribution...")

plt.figure(figsize=(12, 7))

sns.histplot(
    monthly_returns,
    bins=30,
    kde=True,
)

plt.title("Distribution of NIFTY 50 Monthly Returns")
plt.xlabel("Monthly Return (%)")
plt.ylabel("Frequency")

plt.grid(True)
plt.tight_layout()

# Save chart
file_path = figures_folder / "nifty50_monthly_return_distribution.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

print(f"Monthly Return Distribution saved: {file_path}")

plt.show()

# ==========================================
# STEP 26: YEARLY RETURNS ANALYSIS
# ==========================================

print("\n" + "=" * 50)
print("YEARLY RETURNS ANALYSIS")
print("=" * 50)

# Set Date as index temporarily
yearly_data = data.set_index("Date")

# Calculate annual returns using year-end closing prices
yearly_returns = (
    yearly_data["Close"]
    .resample("YE")
    .last()
    .pct_change() * 100
)

# Remove missing values
yearly_returns = yearly_returns.dropna()

# Display yearly return statistics
print("\nYearly Returns:")
print(yearly_returns)

print("\nYearly Return Statistics:")
print(yearly_returns.describe())

# ==========================================
# BEST AND WORST YEAR
# ==========================================

best_year_return = yearly_returns.max()
worst_year_return = yearly_returns.min()

best_year = yearly_returns.idxmax().year
worst_year = yearly_returns.idxmin().year

print(f"\nBest Performing Year: {best_year}")
print(f"Best Annual Return: {best_year_return:.2f}%")

print(f"\nWorst Performing Year: {worst_year}")
print(f"Worst Annual Return: {worst_year_return:.2f}%")

# ==========================================
# POSITIVE AND NEGATIVE YEARS
# ==========================================

positive_years = (yearly_returns > 0).sum()
negative_years = (yearly_returns < 0).sum()
neutral_years = (yearly_returns == 0).sum()

total_years = len(yearly_returns)

print("\nYearly Performance Summary:")
print(f"Total Years: {total_years}")
print(f"Positive Years: {positive_years}")
print(f"Negative Years: {negative_years}")
print(f"Neutral Years: {neutral_years}")

positive_year_percentage = (
    positive_years / total_years
) * 100

print(
    f"Positive Year Percentage: "
    f"{positive_year_percentage:.2f}%"
)

# ==========================================
# YEARLY RETURNS VISUALIZATION
# ==========================================

print("\nCreating Yearly Returns Chart...")

plt.figure(figsize=(12, 7))

plt.bar(
    yearly_returns.index.year,
    yearly_returns.values,
)

plt.title("NIFTY 50 Annual Returns (2016-2025)")
plt.xlabel("Year")
plt.ylabel("Annual Return (%)")

plt.xticks(yearly_returns.index.year)
plt.grid(axis="y")

plt.tight_layout()

# Save chart
file_path = figures_folder / "nifty50_yearly_returns.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

print(f"Yearly Returns Chart saved: {file_path}")

plt.show()

# ==========================================
# STEP 27: YEARLY VOLATILITY ANALYSIS
# ==========================================

print("\n" + "=" * 50)
print("YEARLY VOLATILITY ANALYSIS")
print("=" * 50)

# Set Date as index
volatility_data = data.set_index("Date")

# Calculate annualized volatility for each year
yearly_volatility = (
    volatility_data["Daily_Return"]
    .resample("YE")
    .std() * (252 ** 0.5)
)

# Remove missing values
yearly_volatility = yearly_volatility.dropna()

# Display yearly volatility
print("\nYearly Annualized Volatility:")
print(yearly_volatility)

# ==========================================
# VOLATILITY STATISTICS
# ==========================================

print("\nYearly Volatility Statistics:")
print(yearly_volatility.describe())

# ==========================================
# HIGHEST AND LOWEST VOLATILITY YEARS
# ==========================================

highest_volatility = yearly_volatility.max()
lowest_volatility = yearly_volatility.min()

highest_volatility_year = yearly_volatility.idxmax().year
lowest_volatility_year = yearly_volatility.idxmin().year

print(f"\nHighest Volatility Year: {highest_volatility_year}")
print(f"Highest Volatility: {highest_volatility:.2f}%")

print(f"\nLowest Volatility Year: {lowest_volatility_year}")
print(f"Lowest Volatility: {lowest_volatility:.2f}%")

# ==========================================
# YEARLY VOLATILITY VISUALIZATION
# ==========================================

print("\nCreating Yearly Volatility Chart...")

plt.figure(figsize=(12, 7))

plt.bar(
    yearly_volatility.index.year,
    yearly_volatility.values,
)

plt.title("NIFTY 50 Annualized Volatility by Year (2016-2025)")
plt.xlabel("Year")
plt.ylabel("Annualized Volatility (%)")

plt.xticks(yearly_volatility.index.year)
plt.grid(axis="y")

plt.tight_layout()

# Save chart
file_path = figures_folder / "nifty50_yearly_volatility.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

print(f"Yearly Volatility Chart saved: {file_path}")

plt.show()

### Yearly Volatility Analysis Findings
###The annualized volatility analysis reveals significant variations in market risk across the study period. Volatility was particularly elevated in 2020, 
# while comparatively lower volatility was observed during 2017 and 2023. These findings indicate that market risk is time-varying and that volatility should be 
# considered when evaluating investment performance and developing financial prediction models.

# ==========================================
# STEP 28: ROLLING SHARPE RATIO ANALYSIS
# ==========================================

print("\n" + "=" * 50)
print("ROLLING SHARPE RATIO ANALYSIS")
print("=" * 50)

# Calculate rolling average return
rolling_mean = data["Daily_Return"].rolling(window=20).mean()

# Calculate rolling standard deviation
rolling_std = data["Daily_Return"].rolling(window=20).std()

# Calculate rolling Sharpe Ratio
data["Rolling_Sharpe"] = (
    (rolling_mean / rolling_std) * (252 ** 0.5)
)

# Display Rolling Sharpe statistics
print("\nRolling Sharpe Ratio Statistics:")
print(data["Rolling_Sharpe"].describe())

# ==========================================
# HIGHEST AND LOWEST ROLLING SHARPE
# ==========================================

highest_rolling_sharpe = data["Rolling_Sharpe"].max()
lowest_rolling_sharpe = data["Rolling_Sharpe"].min()

highest_sharpe_date = data.loc[
    data["Rolling_Sharpe"].idxmax(), "Date"
]

lowest_sharpe_date = data.loc[
    data["Rolling_Sharpe"].idxmin(), "Date"
]

print(f"\nHighest Rolling Sharpe: {highest_rolling_sharpe:.4f}")
print(f"Date: {highest_sharpe_date}")

print(f"\nLowest Rolling Sharpe: {lowest_rolling_sharpe:.4f}")
print(f"Date: {lowest_sharpe_date}")

# ==========================================
# ROLLING SHARPE VISUALIZATION
# ==========================================

print("\nCreating Rolling Sharpe Ratio Chart...")

plt.figure(figsize=(14, 7))

plt.plot(
    data["Date"],
    data["Rolling_Sharpe"],
    label="20-Day Rolling Sharpe Ratio",
)

plt.axhline(
    y=0,
    linestyle="--",
)

plt.title("NIFTY 50 Rolling Sharpe Ratio (20 Trading Days)")
plt.xlabel("Date")
plt.ylabel("Rolling Sharpe Ratio")

plt.grid(True)
plt.legend()

plt.tight_layout()

# Save chart
file_path = figures_folder / "nifty50_rolling_sharpe.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

print(f"Rolling Sharpe Chart saved: {file_path}")

plt.show()

### Rolling Sharpe Ratio Analysis Findings
### Rolling Sharpe Ratio analysis indicates that the risk-adjusted performance of the NIFTY 50 varied significantly over time. 
# Positive and negative periods were observed throughout the study period, highlighting the dynamic nature of financial market 
# performance and the limitations of relying solely on a single long-term risk-adjusted metric.

# ==========================================
# STEP 29: MONTHLY SEASONALITY ANALYSIS
# ==========================================

print("\n" + "=" * 50)
print("MONTHLY SEASONALITY ANALYSIS")
print("=" * 50)

# Set Date as index
seasonality_data = data.set_index("Date")

# Calculate monthly returns
monthly_returns_seasonality = (
    seasonality_data["Close"]
    .resample("ME")
    .last()
    .pct_change() * 100
)

# Remove missing values
monthly_returns_seasonality = monthly_returns_seasonality.dropna()

# Group returns by calendar month
monthly_seasonality = monthly_returns_seasonality.groupby(
    monthly_returns_seasonality.index.month
)

# Calculate average return for each calendar month
average_monthly_return = monthly_seasonality.mean()

# Calculate median return for each calendar month
median_monthly_return = monthly_seasonality.median()

# Calculate standard deviation for each calendar month
monthly_return_volatility = monthly_seasonality.std()

# Display results
print("\nAverage Monthly Return by Calendar Month:")
print(average_monthly_return)

print("\nMedian Monthly Return by Calendar Month:")
print(median_monthly_return)

print("\nMonthly Return Volatility by Calendar Month:")
print(monthly_return_volatility)

# ==========================================
# BEST AND WORST CALENDAR MONTH
# ==========================================

best_calendar_month = average_monthly_return.idxmax()
worst_calendar_month = average_monthly_return.idxmin()

month_names = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

print("\nSeasonality Summary:")

print(
    f"Best Calendar Month: "
    f"{month_names[best_calendar_month - 1]}"
)

print(
    f"Average Return: "
    f"{average_monthly_return.max():.2f}%"
)

print(
    f"Worst Calendar Month: "
    f"{month_names[worst_calendar_month - 1]}"
)

print(
    f"Average Return: "
    f"{average_monthly_return.min():.2f}%"
)

# ==========================================
# MONTHLY SEASONALITY VISUALIZATION
# ==========================================

print("\nCreating Monthly Seasonality Chart...")

plt.figure(figsize=(12, 7))

plt.bar(
    month_names,
    average_monthly_return.values,
)

plt.title("NIFTY 50 Average Monthly Returns by Calendar Month")
plt.xlabel("Calendar Month")
plt.ylabel("Average Monthly Return (%)")

plt.xticks(rotation=45)
plt.grid(axis="y")

plt.tight_layout()

# Save chart
file_path = figures_folder / "nifty50_monthly_seasonality.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

print(f"Monthly Seasonality Chart saved: {file_path}")

plt.show()

# ==========================================
# MONTHLY SEASONALITY VOLATILITY CHART
# ==========================================

print("\nCreating Monthly Seasonality Volatility Chart...")

plt.figure(figsize=(12, 7))

plt.bar(
    month_names,
    monthly_return_volatility.values,
)

plt.title("NIFTY 50 Monthly Return Volatility by Calendar Month")
plt.xlabel("Calendar Month")
plt.ylabel("Return Standard Deviation (%)")

plt.xticks(rotation=45)
plt.grid(axis="y")

plt.tight_layout()

# Save chart
file_path = figures_folder / "nifty50_monthly_seasonality_volatility.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

print(f"Seasonality Volatility Chart saved: {file_path}")

plt.show()

# ==========================================
# STEP 30: YEAR-OVER-YEAR PERFORMANCE ANALYSIS
# ==========================================

print("\n" + "=" * 50)
print("YEAR-OVER-YEAR PERFORMANCE ANALYSIS")
print("=" * 50)

# Set Date as index
yearly_data = data.set_index("Date")

# Calculate annual returns using year-end closing prices
annual_returns = (
    yearly_data["Close"]
    .resample("YE")
    .last()
    .pct_change() * 100
)

# Remove missing values
annual_returns = annual_returns.dropna()

# Change index to year
annual_returns.index = annual_returns.index.year

# ==========================================
# ANNUAL RETURN STATISTICS
# ==========================================

print("\nAnnual Returns (%):")
print(annual_returns)

print("\nAnnual Return Statistics:")
print(annual_returns.describe())

# ==========================================
# POSITIVE AND NEGATIVE YEARS
# ==========================================

positive_years = annual_returns[annual_returns > 0]

negative_years = annual_returns[annual_returns < 0]

print("\nPerformance Summary:")

print(f"Positive Years: {len(positive_years)}")

print(f"Negative Years: {len(negative_years)}")

print(
    f"Percentage of Positive Years: "
    f"{len(positive_years) / len(annual_returns) * 100:.2f}%"
)

# ==========================================
# BEST AND WORST YEARS
# ==========================================

best_year = annual_returns.idxmax()

worst_year = annual_returns.idxmin()

print("\nBest Performing Year:")
print(f"Year: {best_year}")
print(f"Return: {annual_returns.max():.2f}%")

print("\nWorst Performing Year:")
print(f"Year: {worst_year}")
print(f"Return: {annual_returns.min():.2f}%")

# ==========================================
# ANNUAL RETURN VISUALIZATION
# ==========================================

print("\nCreating Annual Performance Chart...")

plt.figure(figsize=(12, 7))

plt.bar(
    annual_returns.index,
    annual_returns.values,
)

plt.axhline(
    y=0,
    linestyle="--",
)

plt.title("NIFTY 50 Year-over-Year Returns (2016-2025)")

plt.xlabel("Year")

plt.ylabel("Annual Return (%)")

plt.xticks(annual_returns.index)

plt.grid(axis="y")

plt.tight_layout()

# Save chart
file_path = figures_folder / "nifty50_yoy_returns.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

print(f"Annual Performance Chart saved: {file_path}")

plt.show()

# ==========================================
# ANNUAL RETURN DISTRIBUTION
# ==========================================

print("\nCreating Annual Return Distribution...")

plt.figure(figsize=(12, 7))

sns.histplot(
    annual_returns,
    bins=10,
    kde=True,
)

plt.title("Distribution of NIFTY 50 Annual Returns")

plt.xlabel("Annual Return (%)")

plt.ylabel("Frequency")

plt.grid(axis="y")

plt.tight_layout()

# Save chart
file_path = figures_folder / "nifty50_annual_return_distribution.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

print(f"Annual Return Distribution saved: {file_path}")

plt.show()

# ==========================================
# STEP 31: PERFORMANCE SUMMARY DASHBOARD
# ==========================================

print("\n" + "=" * 60)
print("NIFTY 50 PERFORMANCE SUMMARY DASHBOARD")
print("=" * 60)

# ==========================================
# DAILY PERFORMANCE
# ==========================================

daily_returns = data["Daily_Return"].dropna()

average_daily_return = daily_returns.mean()

daily_volatility = daily_returns.std()

best_daily_return = daily_returns.max()

worst_daily_return = daily_returns.min()

positive_days = (daily_returns > 0).sum()

negative_days = (daily_returns < 0).sum()

total_trading_days = len(daily_returns)

positive_day_percentage = (
    positive_days / total_trading_days * 100
)

negative_day_percentage = (
    negative_days / total_trading_days * 100
)

# ==========================================
# CUMULATIVE PERFORMANCE
# ==========================================

total_cumulative_return = data["Cumulative_Return"].iloc[-1]

# ==========================================
# ANNUAL PERFORMANCE
# ==========================================

best_performing_year = annual_returns.idxmax()

best_annual_return = annual_returns.max()

worst_performing_year = annual_returns.idxmin()

worst_annual_return = annual_returns.min()

# ==========================================
# MONTHLY PERFORMANCE
# ==========================================

best_month = average_monthly_return.idxmax()

best_month_return = average_monthly_return.max()

worst_month = average_monthly_return.idxmin()

worst_month_return = average_monthly_return.min()

month_names = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

# ==========================================
# MAXIMUM DRAWDOWN
# ==========================================

maximum_drawdown = data["Drawdown"].min()

# ==========================================
# DISPLAY DASHBOARD
# ==========================================

print("\n📈 OVERALL PERFORMANCE")

print(f"Total Cumulative Return: {total_cumulative_return:.2f}%")

print(f"Average Daily Return: {average_daily_return:.4f}%")

print(f"Daily Volatility: {daily_volatility:.4f}%")

print(f"Best Daily Return: {best_daily_return:.2f}%")

print(f"Worst Daily Return: {worst_daily_return:.2f}%")

print(f"Maximum Drawdown: {maximum_drawdown:.2f}%")

print("\n📅 ANNUAL PERFORMANCE")

print(f"Best Year: {best_performing_year}")

print(f"Best Annual Return: {best_annual_return:.2f}%")

print(f"Worst Year: {worst_performing_year}")

print(f"Worst Annual Return: {worst_annual_return:.2f}%")

print("\n📆 MONTHLY SEASONALITY")

print(f"Best Calendar Month: {month_names[best_month - 1]}")

print(f"Best Average Monthly Return: {best_month_return:.2f}%")

print(f"Worst Calendar Month: {month_names[worst_month - 1]}")

print(f"Worst Average Monthly Return: {worst_month_return:.2f}%")

print("\n📊 TRADING DAY STATISTICS")

print(f"Total Trading Days: {total_trading_days}")

print(f"Positive Trading Days: {positive_days}")

print(f"Negative Trading Days: {negative_days}")

print(f"Positive Day Percentage: {positive_day_percentage:.2f}%")

print(f"Negative Day Percentage: {negative_day_percentage:.2f}%")

# ==========================================
# SAVE DASHBOARD SUMMARY TO TEXT FILE
# ==========================================

summary_file = figures_folder.parent / "nifty50_performance_summary.txt"

with open(summary_file, "w") as file:

    file.write("NIFTY 50 PERFORMANCE SUMMARY\n")
    file.write("=" * 40 + "\n\n")

    file.write(f"Total Cumulative Return: {total_cumulative_return:.2f}%\n")
    file.write(f"Average Daily Return: {average_daily_return:.4f}%\n")
    file.write(f"Daily Volatility: {daily_volatility:.4f}%\n")
    file.write(f"Best Daily Return: {best_daily_return:.2f}%\n")
    file.write(f"Worst Daily Return: {worst_daily_return:.2f}%\n")
    file.write(f"Maximum Drawdown: {maximum_drawdown:.2f}%\n\n")

    file.write(f"Best Year: {best_performing_year}\n")
    file.write(f"Best Annual Return: {best_annual_return:.2f}%\n")

    file.write(f"Worst Year: {worst_performing_year}\n")
    file.write(f"Worst Annual Return: {worst_annual_return:.2f}%\n\n")

    file.write(
        f"Best Calendar Month: "
        f"{month_names[best_month - 1]}\n"
    )

    file.write(
        f"Best Average Monthly Return: "
        f"{best_month_return:.2f}%\n"
    )

    file.write(
        f"Worst Calendar Month: "
        f"{month_names[worst_month - 1]}\n"
    )

    file.write(
        f"Worst Average Monthly Return: "
        f"{worst_month_return:.2f}%\n\n"
    )

    file.write(f"Total Trading Days: {total_trading_days}\n")
    file.write(f"Positive Trading Days: {positive_days}\n")
    file.write(f"Negative Trading Days: {negative_days}\n")

    file.write(
        f"Positive Day Percentage: "
        f"{positive_day_percentage:.2f}%\n"
    )

    file.write(
        f"Negative Day Percentage: "
        f"{negative_day_percentage:.2f}%\n"
    )

print("\nPerformance Summary saved successfully!")

print(f"File Location: {summary_file}")

# ============================================================
# STEP 32: RISK-ADJUSTED PERFORMANCE ANALYSIS
# ============================================================

print("\n" + "=" * 50)
print("RISK-ADJUSTED PERFORMANCE ANALYSIS")
print("=" * 50)

# Calculate average daily return
average_daily_return = data["Daily_Return"].mean()

# Calculate daily volatility
daily_volatility = data["Daily_Return"].std()

# Annualize return and volatility
annualized_return = average_daily_return * 252
annualized_volatility = daily_volatility * (252 ** 0.5)

# Sharpe Ratio (assuming risk-free rate = 0)
sharpe_ratio = annualized_return / annualized_volatility

# Calculate downside deviation
negative_returns = data["Daily_Return"][data["Daily_Return"] < 0]

downside_deviation = negative_returns.std() * (252 ** 0.5)

# Sortino Ratio
sortino_ratio = annualized_return / downside_deviation

# Maximum Drawdown
maximum_drawdown = data["Drawdown"].min()

# Calmar Ratio
calmar_ratio = annualized_return / abs(maximum_drawdown)

# Display results
print(f"Annualized Return: {annualized_return:.2f}%")
print(f"Annualized Volatility: {annualized_volatility:.2f}%")
print(f"Sharpe Ratio: {sharpe_ratio:.4f}")
print(f"Sortino Ratio: {sortino_ratio:.4f}")
print(f"Maximum Drawdown: {maximum_drawdown:.2f}%")
print(f"Calmar Ratio: {calmar_ratio:.4f}")
# ============================================================
# STEP 33: RISK-ADJUSTED PERFORMANCE VISUALIZATION
# ============================================================

print("\nCreating Risk-Adjusted Performance Chart...")

metrics = {
    "Sharpe Ratio": sharpe_ratio,
    "Sortino Ratio": sortino_ratio,
    "Calmar Ratio": calmar_ratio
}

plt.figure(figsize=(10, 6))

plt.bar(metrics.keys(), metrics.values())

plt.title("NIFTY 50 Risk-Adjusted Performance Metrics")
plt.xlabel("Performance Metric")
plt.ylabel("Ratio Value")

plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

# Save chart
file_path = figures_folder / "nifty50_risk_adjusted_metrics.png"

plt.savefig(file_path, dpi=300, bbox_inches="tight")

print(f"Risk-Adjusted Performance Chart saved: {file_path}")

plt.show()

# ============================================================
# STEP 34: FINAL DATA READINESS ASSESSMENT
# ============================================================

print("\n" + "=" * 60)
print("FINAL DATA READINESS ASSESSMENT")
print("=" * 60)

# Dataset shape
print("\n1. DATASET INFORMATION")
print("-" * 40)

print(f"Total Rows: {data.shape[0]}")
print(f"Total Columns: {data.shape[1]}")

# Missing values
print("\n2. MISSING VALUES")
print("-" * 40)

missing_values = data.isnull().sum()

print(missing_values[missing_values > 0])

if data.isnull().sum().sum() == 0:
    print("No missing values found.")

# Duplicate rows
print("\n3. DUPLICATE RECORDS")
print("-" * 40)

duplicate_rows = data.duplicated().sum()

print(f"Duplicate Rows: {duplicate_rows}")

# Data types
print("\n4. DATA TYPES")
print("-" * 40)

print(data.dtypes)

# Date range
print("\n5. DATE RANGE")
print("-" * 40)

print(f"Start Date: {data['Date'].min()}")
print(f"End Date: {data['Date'].max()}")

# Numerical data summary
print("\n6. NUMERICAL DATA SUMMARY")
print("-" * 40)

print(data.select_dtypes(include="number").describe())

# Final assessment
print("\n7. FINAL ASSESSMENT")
print("-" * 40)

# Check missing values in original dataset columns only
original_columns = [
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume"
]

original_missing_values = data[original_columns].isnull().sum().sum()

if (
    original_missing_values == 0
    and duplicate_rows == 0
):
    print("DATASET PASSED BASIC QUALITY CHECKS")
else:
    print("DATASET REQUIRES FURTHER INVESTIGATION")

print(f"Missing values in original columns: {original_missing_values}")
print(f"Duplicate rows: {duplicate_rows}")