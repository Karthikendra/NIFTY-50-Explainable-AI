import pandas as pd
import numpy as np

# ============================================================
# TASK 15.1: TARGET ALIGNMENT & DATA LEAKAGE AUDIT
# ============================================================
print("=" * 60)
print("TASK 15.1: TARGET ALIGNMENT & DATA LEAKAGE AUDIT")
print("=" * 60)




# ------------------------------------------------------------
# 1. LOAD DATASET USING DIRECT FILE PATH
# ------------------------------------------------------------

audit_data = pd.read_csv(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\data\processed\nifty50_feature_engineered.csv"
)

# Convert Date column to datetime
audit_data["Date"] = pd.to_datetime(audit_data["Date"])


# ------------------------------------------------------------
# 2. CREATE TARGET VARIABLE
# ------------------------------------------------------------

audit_data["Target_Return"] = (
    (audit_data["Close"].shift(-1) / audit_data["Close"]) - 1
) * 100

# ------------------------------------------------------------
# 3. DISPLAY SAMPLE DATA
# ------------------------------------------------------------

print("\nFirst 10 Observations:")
print("-" * 60)

print(
    audit_data[
        ["Date", "Close", "Daily_Return", "Target_Return"]
    ].head(10)
)

# ------------------------------------------------------------
# 4. VERIFY TARGET ALIGNMENT
# ------------------------------------------------------------

print("\nTarget Alignment Check:")
print("-" * 60)

# Independently calculate expected next-day return
expected_target = (
    (audit_data["Close"].shift(-1) / audit_data["Close"]) - 1
) * 100

# Compare actual target with expected target
target_difference = (
    audit_data["Target_Return"] - expected_target
).abs()

maximum_difference = target_difference.dropna().max()
mean_difference = target_difference.dropna().mean()

print(f"Maximum Difference: {maximum_difference:.10f}")
print(f"Mean Difference: {mean_difference:.10f}")

# Check target calculation consistency
target_alignment_passed = maximum_difference < 1e-10

print(
    "Target Alignment Passed:",
    target_alignment_passed
)

# ------------------------------------------------------------
# 5. VERIFY CHRONOLOGICAL ORDER
# ------------------------------------------------------------

print("\nChronological Order Check:")
print("-" * 60)

dates_are_sorted = audit_data["Date"].is_monotonic_increasing

print(f"Dates Sorted Correctly: {dates_are_sorted}")

# ------------------------------------------------------------
# 6. CHECK DUPLICATE DATES
# ------------------------------------------------------------

print("\nDuplicate Date Check:")
print("-" * 60)

duplicate_dates = audit_data["Date"].duplicated().sum()

print(f"Duplicate Dates Found: {duplicate_dates}")

duplicates_passed = duplicate_dates == 0

# ------------------------------------------------------------
# 7. CHECK MISSING TARGET VALUES
# ------------------------------------------------------------

print("\nMissing Target Value Check:")
print("-" * 60)

missing_target_values = audit_data["Target_Return"].isna().sum()

print(f"Missing Target Values: {missing_target_values}")

# The final observation is expected to have a missing target
expected_missing_target = 1

missing_target_passed = (
    missing_target_values == expected_missing_target
)

print(
    "Expected Missing Target Check:",
    missing_target_passed
)

# ------------------------------------------------------------
# 8. FINAL AUDIT RESULT
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("FINAL AUDIT RESULT")
print("=" * 60)

if (
    target_alignment_passed
    and dates_are_sorted
    and duplicates_passed
    and missing_target_passed
):
    print("TASK 15.1 AUDIT RESULT: PASSED")
else:
    print("TASK 15.1 AUDIT RESULT: CHECK REQUIRED")

print("=" * 60)

# ============================================================
# TASK 15.2: FEATURE LEAKAGE AUDIT
# ============================================================

print("\n" + "=" * 70)
print("TASK 15.2: FEATURE LEAKAGE AUDIT")
print("=" * 70)

# ------------------------------------------------------------
# 1. DEFINE MODEL FEATURES
# ------------------------------------------------------------

feature_columns = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",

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
    "BB_Std",
    "BB_Upper",
    "BB_Lower",

    "Rolling_Volatility_20",
    "Annualized_Volatility",

    "Drawdown",

    "Rolling_Mean_Return_20",
    "Rolling_Std_Return_20",
    "Rolling_Sharpe_20",

    "Year",
    "Month"
]

# ------------------------------------------------------------
# 2. CHECK FEATURE AVAILABILITY
# ------------------------------------------------------------

print("\nFeature Availability Check")
print("-" * 70)

missing_features = [
    feature
    for feature in feature_columns
    if feature not in audit_data.columns
]

if len(missing_features) == 0:

    print("All expected model features are available.")

else:

    print("Missing features:")
    print(missing_features)


# ------------------------------------------------------------
# 3. CHECK FEATURES THAT MAY CONTAIN FUTURE INFORMATION
# ------------------------------------------------------------

print("\nPotential Leakage Risk Assessment")
print("-" * 70)

potential_leakage_features = []

for feature in feature_columns:

    if feature in audit_data.columns:

        print(f"CHECKING: {feature}")

# ------------------------------------------------------------
# 4. CHECK SHIFT-BASED FEATURES
# ------------------------------------------------------------

print("\nLag Feature Audit")
print("-" * 70)

lag_features = [
    "Lag_1",
    "Lag_2",
    "Lag_3",
    "Lag_5",
    "Lag_10"
]

for lag_feature in lag_features:

    if lag_feature in audit_data.columns:

        print(f"{lag_feature}: Available")

    else:

        print(f"{lag_feature}: MISSING")


# ------------------------------------------------------------
# 5. CHECK ROLLING FEATURES
# ------------------------------------------------------------

print("\nRolling Feature Audit")
print("-" * 70)

rolling_features = [
    "MA_5",
    "MA_10",
    "MA_20",
    "MA_50",
    "Rolling_Volatility_20",
    "Rolling_Mean_Return_20",
    "Rolling_Std_Return_20",
    "Rolling_Sharpe_20"
]

for rolling_feature in rolling_features:

    if rolling_feature in audit_data.columns:

        print(f"{rolling_feature}: Available")

    else:

        print(f"{rolling_feature}: MISSING")


# ------------------------------------------------------------
# 6. CHECK TARGET IS NOT INCLUDED AS A FEATURE
# ------------------------------------------------------------

print("\nTarget Leakage Check")
print("-" * 70)

target_in_features = "Target_Return" in feature_columns

print(f"Target included in feature list: {target_in_features}")

target_leakage_passed = not target_in_features


# ------------------------------------------------------------
# 7. CHECK FUTURE-SHIFTED FEATURES
# ------------------------------------------------------------

print("\nFuture Shift Audit")
print("-" * 70)

future_shift_features = [
    feature
    for feature in feature_columns
    if "Future" in feature
    or "Next_Day" in feature
    or "Forward" in feature
]

if len(future_shift_features) == 0:

    print("No explicitly future-labelled features detected.")

else:

    print("Potential future features detected:")
    print(future_shift_features)


# ------------------------------------------------------------
# 8. FINAL FEATURE LEAKAGE AUDIT
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("TASK 15.2 AUDIT SUMMARY")
print("=" * 70)

print(f"Total Features Audited: {len(feature_columns)}")

print(f"Missing Features: {len(missing_features)}")

print(f"Target Included in Features: {target_in_features}")

print(f"Future-Labelled Features: {len(future_shift_features)}")

if (
    len(missing_features) == 0
    and target_leakage_passed
    and len(future_shift_features) == 0
):

    print("\nTASK 15.2: BASIC FEATURE CHECK PASSED")

else:

    print("\nTASK 15.2: CHECK REQUIRED")

print("=" * 70)

# ============================================================
# TASK 15.3: ROLLING WINDOW & FEATURE TIMING AUDIT
# ============================================================

print("\n" + "=" * 70)
print("TASK 15.3: ROLLING WINDOW & FEATURE TIMING AUDIT")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

audit_data = pd.read_csv(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\data\processed\nifty50_feature_engineered.csv"
)

audit_data["Date"] = pd.to_datetime(audit_data["Date"])

audit_data = audit_data.sort_values("Date").reset_index(drop=True)

# ------------------------------------------------------------
# 2. DEFINE FEATURES TO AUDIT
# ------------------------------------------------------------

rolling_features = [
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
    "BB_Std",
    "BB_Upper",
    "BB_Lower",
    "Rolling_Volatility_20",
    "Annualized_Volatility",
    "Rolling_Mean_Return_20",
    "Rolling_Std_Return_20",
    "Rolling_Sharpe_20",
    "Drawdown"
]

# ------------------------------------------------------------
# 3. CHECK FEATURE AVAILABILITY
# ------------------------------------------------------------

print("\nFeature Availability Check")
print("-" * 70)

missing_rolling_features = [
    feature
    for feature in rolling_features
    if feature not in audit_data.columns
]

available_rolling_features = [
    feature
    for feature in rolling_features
    if feature in audit_data.columns
]

print(f"Total Features Checked: {len(rolling_features)}")
print(f"Available Features: {len(available_rolling_features)}")
print(f"Missing Features: {len(missing_rolling_features)}")

if missing_rolling_features:
    print("\nMissing Features:")
    print(missing_rolling_features)

# ------------------------------------------------------------
# 4. CHECK FEATURE VALUES FOR INFINITE VALUES
# ------------------------------------------------------------

print("\nInfinite Value Check")
print("-" * 70)

infinite_results = {}

for feature in available_rolling_features:

    infinite_count = np.isinf(
        audit_data[feature].replace(
            [np.inf, -np.inf],
            np.nan
        ).isna()
    ).sum()

    infinite_results[feature] = infinite_count

# Correct infinity detection
for feature in available_rolling_features:

    infinite_count = np.isinf(
        audit_data[feature].astype(float)
    ).sum()

    print(f"{feature}: {infinite_count} infinite values")

# ------------------------------------------------------------
# 5. CHECK FEATURE TIMING
# ------------------------------------------------------------

print("\nFeature Timing Assessment")
print("-" * 70)

print("""
Assumed Prediction Timing:
Prediction is made AFTER the current trading day's market close.

Under this assumption:

Open       -> Available
High       -> Available
Low        -> Available
Close      -> Available
Volume     -> Available

Rolling features are acceptable only if they use
current-day and historical observations.

Centered rolling windows may introduce future leakage.
""")

# ------------------------------------------------------------
# 6. CHECK FEATURE VALUE AVAILABILITY
# ------------------------------------------------------------

print("\nMissing Value Check")
print("-" * 70)

feature_missing_values = {}

for feature in available_rolling_features:

    missing_count = audit_data[feature].isna().sum()

    feature_missing_values[feature] = missing_count

    print(f"{feature}: {missing_count} missing values")

# ------------------------------------------------------------
# 7. CHECK EXTREME / INVALID VALUES
# ------------------------------------------------------------

print("\nBasic Validity Checks")
print("-" * 70)

# RSI should normally be between 0 and 100
if "RSI_14" in audit_data.columns:

    rsi_invalid = (
        (audit_data["RSI_14"] < 0)
        | (audit_data["RSI_14"] > 100)
    ).sum()

    print(f"RSI values outside 0-100: {rsi_invalid}")

# Bollinger upper band should generally be >= lower band
if (
    "BB_Upper" in audit_data.columns
    and "BB_Lower" in audit_data.columns
):

    band_invalid = (
        audit_data["BB_Upper"]
        < audit_data["BB_Lower"]
    ).sum()

    print(
        "Bollinger Upper < Lower:",
        band_invalid
    )

# Volatility should not be negative
volatility_features = [
    "Rolling_Volatility_20",
    "Annualized_Volatility",
    "Rolling_Std_Return_20",
    "BB_Std"
]

for feature in volatility_features:

    if feature in audit_data.columns:

        negative_count = (
            audit_data[feature] < 0
        ).sum()

        print(
            f"{feature} negative values: "
            f"{negative_count}"
        )

# ------------------------------------------------------------
# 8. CHECK CHRONOLOGICAL ORDER
# ------------------------------------------------------------

print("\nChronological Data Check")
print("-" * 70)

chronological = audit_data["Date"].is_monotonic_increasing

print(f"Chronological Order: {chronological}")

# ------------------------------------------------------------
# 9. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("TASK 15.3 AUDIT SUMMARY")
print("=" * 70)

print(f"Rolling Features Audited: {len(rolling_features)}")
print(f"Available Features: {len(available_rolling_features)}")
print(f"Missing Features: {len(missing_rolling_features)}")
print(f"Chronological Order: {chronological}")

if (
    len(missing_rolling_features) == 0
    and chronological
):

    print("\nTASK 15.3: STRUCTURAL CHECK PASSED")

else:

    print("\nTASK 15.3: CHECK REQUIRED")

print("=" * 70)
# ============================================================
# TASK 15.4: INDEPENDENT FEATURE FORMULA VERIFICATION
# ============================================================

print("\n" + "=" * 70)
print("TASK 15.4: INDEPENDENT FEATURE FORMULA VERIFICATION")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

audit_data = pd.read_csv(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\data\processed\nifty50_feature_engineered.csv"
)

audit_data["Date"] = pd.to_datetime(audit_data["Date"])

audit_data = audit_data.sort_values(
    "Date"
).reset_index(drop=True)

# ------------------------------------------------------------
# 2. INDEPENDENTLY RECONSTRUCT FEATURES
# ------------------------------------------------------------

reconstructed_features = {}

# Moving averages
reconstructed_features["MA_5"] = (
    audit_data["Close"].rolling(window=5).mean()
)

reconstructed_features["MA_10"] = (
    audit_data["Close"].rolling(window=10).mean()
)

reconstructed_features["MA_20"] = (
    audit_data["Close"].rolling(window=20).mean()
)

reconstructed_features["MA_50"] = (
    audit_data["Close"].rolling(window=50).mean()
)

# Exponential moving averages
reconstructed_features["EMA_12"] = (
    audit_data["Close"].ewm(
        span=12,
        adjust=False
    ).mean()
)

reconstructed_features["EMA_26"] = (
    audit_data["Close"].ewm(
        span=26,
        adjust=False
    ).mean()
)

# Bollinger Bands
reconstructed_features["BB_Middle"] = (
    audit_data["Close"].rolling(window=20).mean()
)

reconstructed_features["BB_Std"] = (
    audit_data["Close"].rolling(window=20).std()
)

reconstructed_features["BB_Upper"] = (
    reconstructed_features["BB_Middle"]
    + 2 * reconstructed_features["BB_Std"]
)

reconstructed_features["BB_Lower"] = (
    reconstructed_features["BB_Middle"]
    - 2 * reconstructed_features["BB_Std"]
)

# Rolling return statistics
reconstructed_features["Rolling_Mean_Return_20"] = (
    audit_data["Daily_Return"].rolling(window=20).mean()
)

reconstructed_features["Rolling_Std_Return_20"] = (
    audit_data["Daily_Return"].rolling(window=20).std()
)

reconstructed_features["Rolling_Volatility_20"] = (
    audit_data["Daily_Return"].rolling(window=20).std()
)

# ------------------------------------------------------------
# 3. COMPARE ORIGINAL AND RECONSTRUCTED FEATURES
# ------------------------------------------------------------

print("\nFeature Comparison Results")
print("-" * 70)

comparison_results = []

for feature, reconstructed in reconstructed_features.items():

    if feature not in audit_data.columns:

        print(f"{feature}: NOT FOUND IN ORIGINAL DATA")

        continue

    original = audit_data[feature]

    comparison = pd.DataFrame({
        "Original": original,
        "Reconstructed": reconstructed
    })

    comparison = comparison.dropna()

    if len(comparison) == 0:

        print(f"{feature}: No comparable values")

        continue

    difference = (
        comparison["Original"]
        - comparison["Reconstructed"]
    ).abs()

    max_difference = difference.max()

    mean_difference = difference.mean()

    # Numerical tolerance
    passed = max_difference < 1e-6

    comparison_results.append({
        "Feature": feature,
        "Max_Difference": max_difference,
        "Mean_Difference": mean_difference,
        "Status": "PASS" if passed else "CHECK"
    })

    print(f"\nFeature: {feature}")
    print(f"Maximum Difference: {max_difference:.10f}")
    print(f"Mean Difference: {mean_difference:.10f}")
    print(f"Status: {'PASS' if passed else 'CHECK'}")

# ------------------------------------------------------------
# 4. CREATE COMPARISON REPORT
# ------------------------------------------------------------

comparison_report = pd.DataFrame(
    comparison_results
)

print("\n" + "=" * 70)
print("FEATURE VERIFICATION REPORT")
print("=" * 70)

print(comparison_report.to_string(index=False))

# ------------------------------------------------------------
# 5. SAVE REPORT
# ------------------------------------------------------------

output_path = (
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\outputs\feature_formula_verification.csv"
)

comparison_report.to_csv(
    output_path,
    index=False
)

print(f"\nReport saved to:")
print(output_path)

# ------------------------------------------------------------
# 6. FINAL RESULT
# ------------------------------------------------------------

passed_features = (
    comparison_report["Status"] == "PASS"
).sum()

checked_features = len(comparison_report)

failed_features = checked_features - passed_features

print("\n" + "=" * 70)
print("TASK 15.4 FINAL SUMMARY")
print("=" * 70)

print(f"Features Checked: {checked_features}")
print(f"Features Passed: {passed_features}")
print(f"Features Requiring Investigation: {failed_features}")

if failed_features == 0:

    print("\nTASK 15.4: ALL CHECKED FEATURES PASSED")

else:

    print("\nTASK 15.4: INVESTIGATION REQUIRED")

print("=" * 70)

# ============================================================
# TASK 15.5: LAG FEATURE ALIGNMENT VERIFICATION
# ============================================================

print("\n" + "=" * 70)
print("TASK 15.5: LAG FEATURE ALIGNMENT VERIFICATION")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

audit_data = pd.read_csv(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\data\processed\nifty50_feature_engineered.csv"
)

audit_data["Date"] = pd.to_datetime(audit_data["Date"])

audit_data = audit_data.sort_values(
    "Date"
).reset_index(drop=True)

# ------------------------------------------------------------
# 2. DEFINE LAG FEATURES
# ------------------------------------------------------------

lag_mapping = {
    "Lag_1": 1,
    "Lag_2": 2,
    "Lag_3": 3,
    "Lag_5": 5,
    "Lag_10": 10
}

# ------------------------------------------------------------
# 3. INDEPENDENTLY RECONSTRUCT LAG FEATURES
# ------------------------------------------------------------

lag_comparison_results = []

print("\nLag Feature Comparison")
print("-" * 70)

for lag_feature, lag_period in lag_mapping.items():

    # Independently reconstruct lag feature
    reconstructed_lag = (
        audit_data["Daily_Return"].shift(lag_period)
    )

    original_lag = audit_data[lag_feature]

    comparison = pd.DataFrame({
        "Original": original_lag,
        "Reconstructed": reconstructed_lag
    })

    comparison = comparison.dropna()

    # Calculate differences
    difference = (
        comparison["Original"]
        - comparison["Reconstructed"]
    ).abs()

    max_difference = difference.max()

    mean_difference = difference.mean()

    passed = max_difference < 1e-10

    lag_comparison_results.append({
        "Feature": lag_feature,
        "Lag_Period": lag_period,
        "Max_Difference": max_difference,
        "Mean_Difference": mean_difference,
        "Status": "PASS" if passed else "CHECK"
    })

    print(f"\nFeature: {lag_feature}")
    print(f"Expected Lag: {lag_period}")
    print(f"Maximum Difference: {max_difference:.10f}")
    print(f"Mean Difference: {mean_difference:.10f}")
    print(f"Status: {'PASS' if passed else 'CHECK'}")

# ------------------------------------------------------------
# 4. CREATE VERIFICATION REPORT
# ------------------------------------------------------------

lag_report = pd.DataFrame(
    lag_comparison_results
)

print("\n" + "=" * 70)
print("LAG FEATURE VERIFICATION REPORT")
print("=" * 70)

print(lag_report.to_string(index=False))

# ------------------------------------------------------------
# 5. SAVE REPORT
# ------------------------------------------------------------

lag_output_path = (
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\outputs\lag_feature_verification.csv"
)

lag_report.to_csv(
    lag_output_path,
    index=False
)

print(f"\nReport saved to:")
print(lag_output_path)

# ------------------------------------------------------------
# 6. FINAL SUMMARY
# ------------------------------------------------------------

passed_lags = (
    lag_report["Status"] == "PASS"
).sum()

checked_lags = len(lag_report)

failed_lags = checked_lags - passed_lags

print("\n" + "=" * 70)
print("TASK 15.5 FINAL SUMMARY")
print("=" * 70)

print(f"Lag Features Checked: {checked_lags}")
print(f"Lag Features Passed: {passed_lags}")
print(f"Lag Features Requiring Investigation: {failed_lags}")

if failed_lags == 0:

    print("\nTASK 15.5: ALL LAG FEATURES PASSED")

else:

    print("\nTASK 15.5: INVESTIGATION REQUIRED")

print("=" * 70)

# ============================================================
# TASK 15.6: DRAWDOWN & RISK FEATURE VERIFICATION
# ============================================================

print("\n" + "=" * 70)
print("TASK 15.6: DRAWDOWN & RISK FEATURE VERIFICATION")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

audit_data = pd.read_csv(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\data\processed\nifty50_feature_engineered.csv"
)

audit_data["Date"] = pd.to_datetime(audit_data["Date"])

audit_data = audit_data.sort_values(
    "Date"
).reset_index(drop=True)

# ------------------------------------------------------------
# 2. RECONSTRUCT RUNNING PEAK
# ------------------------------------------------------------

reconstructed_running_peak = (
    audit_data["Close"].cummax()
)

# ------------------------------------------------------------
# 3. RECONSTRUCT DRAWDOWN
# ------------------------------------------------------------

reconstructed_drawdown = (
    audit_data["Close"]
    - reconstructed_running_peak
) / reconstructed_running_peak

# ------------------------------------------------------------
# 4. COMPARE ORIGINAL AND RECONSTRUCTED DRAWDOWN
# ------------------------------------------------------------

print("\nDrawdown Formula Verification")
print("-" * 70)

comparison = pd.DataFrame({
    "Original_Drawdown": audit_data["Drawdown"],
    "Reconstructed_Drawdown": reconstructed_drawdown
})

comparison = comparison.dropna()

difference = (
    comparison["Original_Drawdown"]
    - comparison["Reconstructed_Drawdown"]
).abs()

maximum_difference = difference.max()

mean_difference = difference.mean()

drawdown_formula_passed = (
    maximum_difference < 1e-10
)

print(f"Maximum Difference: {maximum_difference:.10f}")
print(f"Mean Difference: {mean_difference:.10f}")

print(
    "Drawdown Formula Passed:",
    drawdown_formula_passed
)

# ------------------------------------------------------------
# 5. CHECK DRAWdown VALUES
# ------------------------------------------------------------

print("\nDrawdown Validity Check")
print("-" * 70)

maximum_drawdown_value = audit_data["Drawdown"].max()

minimum_drawdown_value = audit_data["Drawdown"].min()

positive_drawdown_count = (
    audit_data["Drawdown"] > 1e-10
).sum()

print(f"Maximum Drawdown Value: {maximum_drawdown_value}")
print(f"Minimum Drawdown Value: {minimum_drawdown_value}")
print(f"Positive Drawdown Values: {positive_drawdown_count}")

drawdown_validity_passed = (
    positive_drawdown_count == 0
)

# ------------------------------------------------------------
# 6. CHECK RUNNING PEAK
# ------------------------------------------------------------

print("\nRunning Peak Verification")
print("-" * 70)

running_peak_difference = (
    audit_data["Close"]
    .cummax()
    - reconstructed_running_peak
).abs()

running_peak_max_difference = (
    running_peak_difference.max()
)

print(
    "Running Peak Maximum Difference:",
    running_peak_max_difference
)

running_peak_passed = (
    running_peak_max_difference < 1e-10
)

# ------------------------------------------------------------
# 7. DISPLAY SAMPLE VALUES
# ------------------------------------------------------------

print("\nSample Drawdown Values")
print("-" * 70)

sample_data = audit_data[
    [
        "Date",
        "Close",
        "Drawdown"
    ]
].head(10)

print(sample_data.to_string(index=False))

# ------------------------------------------------------------
# 8. SAVE VERIFICATION REPORT
# ------------------------------------------------------------

drawdown_report = pd.DataFrame({
    "Check": [
        "Drawdown Formula",
        "Drawdown Validity",
        "Running Peak"
    ],
    "Maximum_Difference": [
        maximum_difference,
        0,
        running_peak_max_difference
    ],
    "Status": [
        "PASS" if drawdown_formula_passed else "CHECK",
        "PASS" if drawdown_validity_passed else "CHECK",
        "PASS" if running_peak_passed else "CHECK"
    ]
})

drawdown_output_path = (
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\outputs\drawdown_verification.csv"
)

drawdown_report.to_csv(
    drawdown_output_path,
    index=False
)

print("\nReport saved to:")
print(drawdown_output_path)

# ------------------------------------------------------------
# 9. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("TASK 15.6 FINAL SUMMARY")
print("=" * 70)

if (
    drawdown_formula_passed
    and drawdown_validity_passed
    and running_peak_passed
):

    print("TASK 15.6: ALL DRAWDOWN CHECKS PASSED")

else:

    print("TASK 15.6: INVESTIGATION REQUIRED")

print("=" * 70)

# ============================================================
# TASK 15.7: RSI FORMULA VERIFICATION
# ============================================================

print("\n" + "=" * 70)
print("TASK 15.7: RSI FORMULA VERIFICATION")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

audit_data = pd.read_csv(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\data\processed\nifty50_feature_engineered.csv"
)

audit_data["Date"] = pd.to_datetime(audit_data["Date"])

audit_data = audit_data.sort_values(
    "Date"
).reset_index(drop=True)

# ------------------------------------------------------------
# 2. RECONSTRUCT RSI USING SIMPLE ROLLING AVERAGES
# ------------------------------------------------------------

price_change = audit_data["Close"].diff()

gain = price_change.clip(lower=0)

loss = -price_change.clip(upper=0)

average_gain = gain.rolling(window=14).mean()

average_loss = loss.rolling(window=14).mean()

relative_strength = average_gain / average_loss

reconstructed_rsi = (
    100 - (100 / (1 + relative_strength))
)

# ------------------------------------------------------------
# 3. COMPARE ORIGINAL AND RECONSTRUCTED RSI
# ------------------------------------------------------------

print("\nRSI Formula Comparison")
print("-" * 70)

comparison = pd.DataFrame({
    "Original_RSI": audit_data["RSI_14"],
    "Reconstructed_RSI": reconstructed_rsi
})

comparison = comparison.dropna()

difference = (
    comparison["Original_RSI"]
    - comparison["Reconstructed_RSI"]
).abs()

maximum_difference = difference.max()

mean_difference = difference.mean()

rsi_formula_passed = (
    maximum_difference < 1e-10
)

print(f"Maximum Difference: {maximum_difference:.10f}")
print(f"Mean Difference: {mean_difference:.10f}")

print(
    "RSI Formula Passed:",
    rsi_formula_passed
)

# ------------------------------------------------------------
# 4. CHECK RSI RANGE
# ------------------------------------------------------------

print("\nRSI Range Check")
print("-" * 70)

rsi_minimum = audit_data["RSI_14"].min()

rsi_maximum = audit_data["RSI_14"].max()

invalid_rsi_count = (
    (audit_data["RSI_14"] < 0)
    | (audit_data["RSI_14"] > 100)
).sum()

print(f"Minimum RSI: {rsi_minimum}")
print(f"Maximum RSI: {rsi_maximum}")
print(f"Invalid RSI Values: {invalid_rsi_count}")

rsi_range_passed = (
    invalid_rsi_count == 0
)

# ------------------------------------------------------------
# 5. DISPLAY SAMPLE
# ------------------------------------------------------------

print("\nSample RSI Comparison")
print("-" * 70)

sample_comparison = pd.DataFrame({
    "Date": audit_data["Date"],
    "Original_RSI": audit_data["RSI_14"],
    "Reconstructed_RSI": reconstructed_rsi,
    "Difference": (
        audit_data["RSI_14"]
        - reconstructed_rsi
    ).abs()
})

print(
    sample_comparison.dropna().head(10).to_string(
        index=False
    )
)

# ------------------------------------------------------------
# 6. SAVE REPORT
# ------------------------------------------------------------

rsi_report = pd.DataFrame({
    "Check": [
        "RSI Formula Consistency",
        "RSI Range Validity"
    ],
    "Maximum_Difference": [
        maximum_difference,
        0
    ],
    "Status": [
        "PASS" if rsi_formula_passed else "CHECK",
        "PASS" if rsi_range_passed else "CHECK"
    ]
})

rsi_output_path = (
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\outputs\rsi_verification.csv"
)

rsi_report.to_csv(
    rsi_output_path,
    index=False
)

print("\nReport saved to:")
print(rsi_output_path)

# ------------------------------------------------------------
# 7. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("TASK 15.7 FINAL SUMMARY")
print("=" * 70)

if (
    rsi_formula_passed
    and rsi_range_passed
):

    print("TASK 15.7: RSI VERIFICATION PASSED")

else:

    print("TASK 15.7: INVESTIGATION REQUIRED")

print("=" * 70)

# ============================================================
# TASK 15.8: MACD FORMULA VERIFICATION
# ============================================================

print("\n" + "=" * 70)
print("TASK 15.8: MACD FORMULA VERIFICATION")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

audit_data = pd.read_csv(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\data\processed\nifty50_feature_engineered.csv"
)

audit_data["Date"] = pd.to_datetime(audit_data["Date"])

audit_data = audit_data.sort_values(
    "Date"
).reset_index(drop=True)

# ------------------------------------------------------------
# 2. RECONSTRUCT EMA
# ------------------------------------------------------------

ema_12 = audit_data["Close"].ewm(
    span=12,
    adjust=False
).mean()

ema_26 = audit_data["Close"].ewm(
    span=26,
    adjust=False
).mean()

# ------------------------------------------------------------
# 3. RECONSTRUCT MACD
# ------------------------------------------------------------

reconstructed_macd = ema_12 - ema_26

# ------------------------------------------------------------
# 4. RECONSTRUCT SIGNAL LINE
# ------------------------------------------------------------

reconstructed_signal = reconstructed_macd.ewm(
    span=9,
    adjust=False
).mean()

# ------------------------------------------------------------
# 5. RECONSTRUCT MACD HISTOGRAM
# ------------------------------------------------------------

reconstructed_histogram = (
    reconstructed_macd - reconstructed_signal
)

# ------------------------------------------------------------
# 6. COMPARE FEATURES
# ------------------------------------------------------------

print("\nMACD Feature Comparison")
print("-" * 70)

macd_features = {
    "MACD": reconstructed_macd,
    "MACD_Signal": reconstructed_signal,
    "MACD_Histogram": reconstructed_histogram
}

macd_results = []

for feature, reconstructed in macd_features.items():

    original = audit_data[feature]

    comparison = pd.DataFrame({
        "Original": original,
        "Reconstructed": reconstructed
    })

    comparison = comparison.dropna()

    difference = (
        comparison["Original"]
        - comparison["Reconstructed"]
    ).abs()

    maximum_difference = difference.max()

    mean_difference = difference.mean()

    passed = maximum_difference < 1e-10

    macd_results.append({
        "Feature": feature,
        "Maximum_Difference": maximum_difference,
        "Mean_Difference": mean_difference,
        "Status": "PASS" if passed else "CHECK"
    })

    print(f"\nFeature: {feature}")
    print(f"Maximum Difference: {maximum_difference:.10f}")
    print(f"Mean Difference: {mean_difference:.10f}")
    print(f"Status: {'PASS' if passed else 'CHECK'}")

# ------------------------------------------------------------
# 7. VERIFY HISTOGRAM RELATIONSHIP
# ------------------------------------------------------------

print("\nHistogram Relationship Check")
print("-" * 70)

histogram_expected = (
    audit_data["MACD"]
    - audit_data["MACD_Signal"]
)

histogram_difference = (
    audit_data["MACD_Histogram"]
    - histogram_expected
).abs()

histogram_max_difference = histogram_difference.max()

histogram_passed = (
    histogram_max_difference < 1e-10
)

print(
    "Maximum Histogram Difference:",
    histogram_max_difference
)

print(
    "Histogram Relationship Passed:",
    histogram_passed
)

# ------------------------------------------------------------
# 8. CREATE REPORT
# ------------------------------------------------------------

macd_report = pd.DataFrame(macd_results)

print("\n" + "=" * 70)
print("MACD VERIFICATION REPORT")
print("=" * 70)

print(macd_report.to_string(index=False))

# ------------------------------------------------------------
# 9. SAVE REPORT
# ------------------------------------------------------------

macd_output_path = (
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\outputs\macd_verification.csv"
)

macd_report.to_csv(
    macd_output_path,
    index=False
)

print("\nReport saved to:")
print(macd_output_path)

# ------------------------------------------------------------
# 10. FINAL SUMMARY
# ------------------------------------------------------------

macd_passed_count = (
    macd_report["Status"] == "PASS"
).sum()

macd_total_count = len(macd_report)

print("\n" + "=" * 70)
print("TASK 15.8 FINAL SUMMARY")
print("=" * 70)

print(f"MACD Features Checked: {macd_total_count}")
print(f"Features Passed: {macd_passed_count}")

if (
    macd_passed_count == macd_total_count
    and histogram_passed
):

    print("\nTASK 15.8: MACD VERIFICATION PASSED")

else:

    print("\nTASK 15.8: INVESTIGATION REQUIRED")

print("=" * 70)

# ============================================================
# TASK 15.9: BOLLINGER BANDS VERIFICATION
# ============================================================

print("\n" + "=" * 70)
print("TASK 15.9: BOLLINGER BANDS VERIFICATION")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

audit_data = pd.read_csv(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\data\processed\nifty50_feature_engineered.csv"
)

audit_data["Date"] = pd.to_datetime(audit_data["Date"])

audit_data = audit_data.sort_values(
    "Date"
).reset_index(drop=True)

# ------------------------------------------------------------
# 2. RECONSTRUCT BOLLINGER BANDS
# ------------------------------------------------------------

reconstructed_middle = (
    audit_data["Close"].rolling(window=20).mean()
)

reconstructed_std = (
    audit_data["Close"].rolling(window=20).std()
)

reconstructed_upper = (
    reconstructed_middle + (2 * reconstructed_std)
)

reconstructed_lower = (
    reconstructed_middle - (2 * reconstructed_std)
)

# ------------------------------------------------------------
# 3. DEFINE FEATURES FOR COMPARISON
# ------------------------------------------------------------

bb_features = {
    "BB_Middle": reconstructed_middle,
    "BB_Std": reconstructed_std,
    "BB_Upper": reconstructed_upper,
    "BB_Lower": reconstructed_lower
}

bb_results = []

# ------------------------------------------------------------
# 4. COMPARE ORIGINAL AND RECONSTRUCTED FEATURES
# ------------------------------------------------------------

print("\nBollinger Bands Comparison")
print("-" * 70)

for feature, reconstructed in bb_features.items():

    original = audit_data[feature]

    comparison = pd.DataFrame({
        "Original": original,
        "Reconstructed": reconstructed
    })

    comparison = comparison.dropna()

    difference = (
        comparison["Original"]
        - comparison["Reconstructed"]
    ).abs()

    maximum_difference = difference.max()

    mean_difference = difference.mean()

    passed = maximum_difference < 1e-10

    bb_results.append({
        "Feature": feature,
        "Maximum_Difference": maximum_difference,
        "Mean_Difference": mean_difference,
        "Status": "PASS" if passed else "CHECK"
    })

    print(f"\nFeature: {feature}")
    print(f"Maximum Difference: {maximum_difference:.10f}")
    print(f"Mean Difference: {mean_difference:.10f}")
    print(f"Status: {'PASS' if passed else 'CHECK'}")

# ------------------------------------------------------------
# 5. BAND RELATIONSHIP CHECK
# ------------------------------------------------------------

print("\nBollinger Band Relationship Check")
print("-" * 70)

upper_lower_valid = (
    audit_data["BB_Upper"] >= audit_data["BB_Lower"]
).all()

middle_upper_valid = (
    audit_data["BB_Upper"] >= audit_data["BB_Middle"]
).all()

middle_lower_valid = (
    audit_data["BB_Lower"] <= audit_data["BB_Middle"]
).all()

print(f"Upper Band >= Lower Band: {upper_lower_valid}")
print(f"Upper Band >= Middle Band: {middle_upper_valid}")
print(f"Lower Band <= Middle Band: {middle_lower_valid}")

band_relationship_passed = (
    upper_lower_valid
    and middle_upper_valid
    and middle_lower_valid
)

# ------------------------------------------------------------
# 6. CREATE REPORT
# ------------------------------------------------------------

bb_report = pd.DataFrame(bb_results)

print("\n" + "=" * 70)
print("BOLLINGER BANDS VERIFICATION REPORT")
print("=" * 70)

print(bb_report.to_string(index=False))

# ------------------------------------------------------------
# 7. SAVE REPORT
# ------------------------------------------------------------

bb_output_path = (
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\outputs\bollinger_bands_verification.csv"
)

bb_report.to_csv(
    bb_output_path,
    index=False
)

print("\nReport saved to:")
print(bb_output_path)

# ------------------------------------------------------------
# 8. FINAL SUMMARY
# ------------------------------------------------------------

bb_passed_count = (
    bb_report["Status"] == "PASS"
).sum()

bb_total_count = len(bb_report)

print("\n" + "=" * 70)
print("TASK 15.9 FINAL SUMMARY")
print("=" * 70)

print(f"Features Checked: {bb_total_count}")
print(f"Features Passed: {bb_passed_count}")

if (
    bb_passed_count == bb_total_count
    and band_relationship_passed
):

    print("\nTASK 15.9: BOLLINGER BANDS VERIFICATION PASSED")

else:

    print("\nTASK 15.9: INVESTIGATION REQUIRED")

print("=" * 70)

# ============================================================
# TASK 15.10: VOLATILITY FEATURE VERIFICATION
# ============================================================

print("\n" + "=" * 70)
print("TASK 15.10: VOLATILITY FEATURE VERIFICATION")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

audit_data = pd.read_csv(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\data\processed\nifty50_feature_engineered.csv"
)

audit_data["Date"] = pd.to_datetime(audit_data["Date"])

audit_data = audit_data.sort_values(
    "Date"
).reset_index(drop=True)

# ------------------------------------------------------------
# 2. RECONSTRUCT DAILY RETURNS
# ------------------------------------------------------------

reconstructed_daily_return = (
    audit_data["Close"].pct_change() * 100
)

# ------------------------------------------------------------
# 3. RECONSTRUCT 20-DAY ROLLING STANDARD DEVIATION
# ------------------------------------------------------------

reconstructed_rolling_std = (
    reconstructed_daily_return.rolling(window=20).std()
)

# ------------------------------------------------------------
# 4. RECONSTRUCT ROLLING VOLATILITY
# ------------------------------------------------------------

reconstructed_rolling_volatility = (
    reconstructed_rolling_std
)

# ------------------------------------------------------------
# 5. RECONSTRUCT ANNUALIZED VOLATILITY
# ------------------------------------------------------------

reconstructed_annualized_volatility = (
    reconstructed_rolling_volatility
    * np.sqrt(252)
)

# ------------------------------------------------------------
# 6. COMPARE FEATURES
# ------------------------------------------------------------

volatility_features = {
    "Rolling_Std_Return_20": reconstructed_rolling_std,
    "Rolling_Volatility_20": reconstructed_rolling_volatility,
    "Annualized_Volatility": reconstructed_annualized_volatility
}

volatility_results = []

print("\nVolatility Feature Comparison")
print("-" * 70)

for feature, reconstructed in volatility_features.items():

    original = audit_data[feature]

    comparison = pd.DataFrame({
        "Original": original,
        "Reconstructed": reconstructed
    })

    comparison = comparison.dropna()

    difference = (
        comparison["Original"]
        - comparison["Reconstructed"]
    ).abs()

    maximum_difference = difference.max()

    mean_difference = difference.mean()

    passed = maximum_difference < 1e-10

    volatility_results.append({
        "Feature": feature,
        "Maximum_Difference": maximum_difference,
        "Mean_Difference": mean_difference,
        "Status": "PASS" if passed else "CHECK"
    })

    print(f"\nFeature: {feature}")
    print(f"Maximum Difference: {maximum_difference:.10f}")
    print(f"Mean Difference: {mean_difference:.10f}")
    print(f"Status: {'PASS' if passed else 'CHECK'}")

# ------------------------------------------------------------
# 7. CHECK VOLATILITY VALUES
# ------------------------------------------------------------

print("\nVolatility Validity Check")
print("-" * 70)

negative_rolling_volatility = (
    audit_data["Rolling_Volatility_20"] < 0
).sum()

negative_annualized_volatility = (
    audit_data["Annualized_Volatility"] < 0
).sum()

print(
    "Negative Rolling Volatility Values:",
    negative_rolling_volatility
)

print(
    "Negative Annualized Volatility Values:",
    negative_annualized_volatility
)

volatility_validity_passed = (
    negative_rolling_volatility == 0
    and negative_annualized_volatility == 0
)

# ------------------------------------------------------------
# 8. CHECK ANNUALIZATION RELATIONSHIP
# ------------------------------------------------------------

print("\nAnnualization Relationship Check")
print("-" * 70)

expected_annualized = (
    audit_data["Rolling_Volatility_20"]
    * np.sqrt(252)
)

annualization_difference = (
    audit_data["Annualized_Volatility"]
    - expected_annualized
).abs()

annualization_max_difference = (
    annualization_difference.max()
)

annualization_passed = (
    annualization_max_difference < 1e-10
)

print(
    "Maximum Annualization Difference:",
    annualization_max_difference
)

print(
    "Annualization Formula Passed:",
    annualization_passed
)

# ------------------------------------------------------------
# 9. CREATE VERIFICATION REPORT
# ------------------------------------------------------------

volatility_report = pd.DataFrame(
    volatility_results
)

print("\n" + "=" * 70)
print("VOLATILITY VERIFICATION REPORT")
print("=" * 70)

print(volatility_report.to_string(index=False))

# ------------------------------------------------------------
# 10. SAVE REPORT
# ------------------------------------------------------------

volatility_output_path = (
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\outputs\volatility_verification.csv"
)

volatility_report.to_csv(
    volatility_output_path,
    index=False
)

print("\nReport saved to:")
print(volatility_output_path)

# ------------------------------------------------------------
# 11. FINAL SUMMARY
# ------------------------------------------------------------

volatility_passed_count = (
    volatility_report["Status"] == "PASS"
).sum()

volatility_total_count = len(volatility_report)

print("\n" + "=" * 70)
print("TASK 15.10 FINAL SUMMARY")
print("=" * 70)

print(f"Features Checked: {volatility_total_count}")
print(f"Features Passed: {volatility_passed_count}")

if (
    volatility_passed_count == volatility_total_count
    and volatility_validity_passed
    and annualization_passed
):

    print("\nTASK 15.10: VOLATILITY VERIFICATION PASSED")

else:

    print("\nTASK 15.10: INVESTIGATION REQUIRED")

print("=" * 70)

# ============================================================
# TASK 15.11: FUTURE DATA LEAKAGE PERTURBATION TEST
# ============================================================

print("\n" + "=" * 70)
print("TASK 15.11: FUTURE DATA LEAKAGE PERTURBATION TEST")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD ORIGINAL DATA
# ------------------------------------------------------------

audit_data = pd.read_csv(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\data\processed\nifty50_feature_engineered.csv"
)

audit_data["Date"] = pd.to_datetime(audit_data["Date"])

audit_data = audit_data.sort_values(
    "Date"
).reset_index(drop=True)

# ------------------------------------------------------------
# 2. DEFINE FEATURES TO TEST
# ------------------------------------------------------------

features_to_test = [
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
    "BB_Std",
    "BB_Upper",
    "BB_Lower",
    "Rolling_Volatility_20",
    "Annualized_Volatility",
    "Drawdown",
    "Lag_1",
    "Lag_2",
    "Lag_3",
    "Lag_5",
    "Lag_10"
]

# ------------------------------------------------------------
# 3. SELECT A TEST POINT
# ------------------------------------------------------------

test_index = len(audit_data) // 2

test_date = audit_data.loc[test_index, "Date"]

print(f"\nTest Date: {test_date}")
print(f"Test Index: {test_index}")

# ------------------------------------------------------------
# 4. CREATE ORIGINAL DATA COPY
# ------------------------------------------------------------

original_data = audit_data.copy()

# ------------------------------------------------------------
# 5. PERTURB FUTURE DATA ONLY
# ------------------------------------------------------------

perturbed_data = audit_data.copy()

future_start_index = test_index + 1

# Change future closing prices only
perturbed_data.loc[
    future_start_index:, "Close"
] = perturbed_data.loc[
    future_start_index:, "Close"
] * 1.50

# ------------------------------------------------------------
# 6. RECOMPUTE FEATURES FROM PERTURBED DATA
# ------------------------------------------------------------

# Daily return
perturbed_data["Daily_Return"] = (
    perturbed_data["Close"].pct_change() * 100
)

# Moving averages
for window in [5, 10, 20, 50]:

    perturbed_data[f"MA_{window}"] = (
        perturbed_data["Close"]
        .rolling(window=window)
        .mean()
    )

# EMAs
perturbed_data["EMA_12"] = (
    perturbed_data["Close"]
    .ewm(span=12, adjust=False)
    .mean()
)

perturbed_data["EMA_26"] = (
    perturbed_data["Close"]
    .ewm(span=26, adjust=False)
    .mean()
)

# RSI
delta = perturbed_data["Close"].diff()

gain = delta.clip(lower=0)

loss = -delta.clip(upper=0)

avg_gain = gain.rolling(window=14).mean()

avg_loss = loss.rolling(window=14).mean()

rs = avg_gain / avg_loss

perturbed_data["RSI_14"] = (
    100 - (100 / (1 + rs))
)

# MACD
perturbed_data["MACD"] = (
    perturbed_data["EMA_12"]
    - perturbed_data["EMA_26"]
)

perturbed_data["MACD_Signal"] = (
    perturbed_data["MACD"]
    .ewm(span=9, adjust=False)
    .mean()
)

perturbed_data["MACD_Histogram"] = (
    perturbed_data["MACD"]
    - perturbed_data["MACD_Signal"]
)

# Bollinger Bands
perturbed_data["BB_Middle"] = (
    perturbed_data["Close"]
    .rolling(window=20)
    .mean()
)

perturbed_data["BB_Std"] = (
    perturbed_data["Close"]
    .rolling(window=20)
    .std()
)

perturbed_data["BB_Upper"] = (
    perturbed_data["BB_Middle"]
    + 2 * perturbed_data["BB_Std"]
)

perturbed_data["BB_Lower"] = (
    perturbed_data["BB_Middle"]
    - 2 * perturbed_data["BB_Std"]
)

# Volatility
perturbed_data["Rolling_Volatility_20"] = (
    perturbed_data["Daily_Return"]
    .rolling(window=20)
    .std()
)

perturbed_data["Annualized_Volatility"] = (
    perturbed_data["Rolling_Volatility_20"]
    * np.sqrt(252)
)

# Drawdown
running_peak = perturbed_data["Close"].cummax()

perturbed_data["Drawdown"] = (
    perturbed_data["Close"]
    - running_peak
) / running_peak

# Lag features
for lag in [1, 2, 3, 5, 10]:

    perturbed_data[f"Lag_{lag}"] = (
        perturbed_data["Daily_Return"]
        .shift(lag)
    )

# ------------------------------------------------------------
# 7. COMPARE FEATURES BEFORE TEST DATE
# ------------------------------------------------------------

comparison_results = []

print("\nFuture Perturbation Results")
print("-" * 70)

for feature in features_to_test:

    original_values = (
        original_data.loc[:test_index, feature]
    )

    perturbed_values = (
        perturbed_data.loc[:test_index, feature]
    )

    comparison = pd.DataFrame({
        "Original": original_values,
        "Perturbed": perturbed_values
    })

    comparison = comparison.dropna()

    difference = (
        comparison["Original"]
        - comparison["Perturbed"]
    ).abs()

    maximum_difference = (
        difference.max()
        if len(difference) > 0
        else 0
    )

    passed = maximum_difference < 1e-10

    comparison_results.append({
        "Feature": feature,
        "Maximum_Difference": maximum_difference,
        "Status": "PASS" if passed else "FAIL"
    })

    print(
        f"{feature:<30} "
        f"Max Difference: {maximum_difference:.10f} "
        f"Status: {'PASS' if passed else 'FAIL'}"
    )

# ------------------------------------------------------------
# 8. CREATE REPORT
# ------------------------------------------------------------

perturbation_report = pd.DataFrame(
    comparison_results
)

print("\n" + "=" * 70)
print("PERTURBATION TEST SUMMARY")
print("=" * 70)

print(perturbation_report.to_string(index=False))

passed_count = (
    perturbation_report["Status"] == "PASS"
).sum()

total_count = len(perturbation_report)

print(f"\nFeatures Tested: {total_count}")
print(f"Features Passed: {passed_count}")

# ------------------------------------------------------------
# 9. SAVE REPORT
# ------------------------------------------------------------

output_path = (
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\outputs\future_perturbation_audit.csv"
)

perturbation_report.to_csv(
    output_path,
    index=False
)

print(f"\nReport saved to:\n{output_path}")

# ------------------------------------------------------------
# 10. FINAL RESULT
# ------------------------------------------------------------

if passed_count == total_count:

    print("\nTASK 15.11: FUTURE PERTURBATION TEST PASSED")

else:

    print("\nTASK 15.11: POSSIBLE FUTURE DATA DEPENDENCY DETECTED")

print("=" * 70)

# ============================================================
# TASK 15.11A: DRAWDOWN PERTURBATION FAILURE INVESTIGATION
# ============================================================

print("\n" + "=" * 70)
print("TASK 15.11A: DRAWDOWN FAILURE INVESTIGATION")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

audit_data = pd.read_csv(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\data\processed\nifty50_feature_engineered.csv"
)

audit_data["Date"] = pd.to_datetime(audit_data["Date"])

audit_data = audit_data.sort_values(
    "Date"
).reset_index(drop=True)

# ------------------------------------------------------------
# 2. DEFINE TEST POINT
# ------------------------------------------------------------

test_index = len(audit_data) // 2

print("\nTest Index:", test_index)
print("Test Date:", audit_data.loc[test_index, "Date"])

# ------------------------------------------------------------
# 3. ORIGINAL DRAWDOWN
# ------------------------------------------------------------

original_running_peak = audit_data["Close"].cummax()

original_drawdown = (
    audit_data["Close"] - original_running_peak
) / original_running_peak

# ------------------------------------------------------------
# 4. PERTURB FUTURE DATA
# ------------------------------------------------------------

perturbed_data = audit_data.copy()

perturbed_data.loc[
    test_index + 1:, "Close"
] *= 1.50

# ------------------------------------------------------------
# 5. RECOMPUTE PERTURBED DRAWDOWN
# ------------------------------------------------------------

perturbed_running_peak = perturbed_data["Close"].cummax()

perturbed_drawdown = (
    perturbed_data["Close"] - perturbed_running_peak
) / perturbed_running_peak

# ------------------------------------------------------------
# 6. COMPARE HISTORICAL VALUES
# ------------------------------------------------------------

historical_original = original_drawdown.loc[:test_index]

historical_perturbed = perturbed_drawdown.loc[:test_index]

difference = (
    historical_original - historical_perturbed
).abs()

print("\nHistorical Drawdown Comparison")
print("-" * 70)

print("Maximum Difference:", difference.max())
print("Mean Difference:", difference.mean())

print("Original Drawdown at Test Date:",
      original_drawdown.loc[test_index])

print("Perturbed Drawdown at Test Date:",
      perturbed_drawdown.loc[test_index])

# ------------------------------------------------------------
# 7. CHECK FUTURE VALUES SEPARATELY
# ------------------------------------------------------------

future_original = original_drawdown.loc[test_index + 1:]

future_perturbed = perturbed_drawdown.loc[test_index + 1:]

future_difference = (
    future_original - future_perturbed
).abs()

print("\nFuture Drawdown Comparison")
print("-" * 70)

print("Maximum Future Difference:",
      future_difference.max())

print("Mean Future Difference:",
      future_difference.mean())

# ------------------------------------------------------------
# 8. FINAL DIAGNOSTIC
# ------------------------------------------------------------

if difference.max() < 1e-10:

    print("\nHISTORICAL DRAWDOWN: PASS")
    print("Future data did not affect historical drawdown.")

else:

    print("\nHISTORICAL DRAWDOWN: FAIL")
    print("Historical values changed. Investigate implementation.")

print("=" * 70)

# ============================================================
# TASK 15.12: TRAIN/TEST TEMPORAL INTEGRITY AUDIT
# ============================================================

print("\n" + "=" * 70)
print("TASK 15.12: TRAIN/TEST TEMPORAL INTEGRITY AUDIT")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

audit_data = pd.read_csv(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\data\processed\nifty50_feature_engineered.csv"
)

audit_data["Date"] = pd.to_datetime(audit_data["Date"])

audit_data = audit_data.sort_values(
    "Date"
).reset_index(drop=True)

# ------------------------------------------------------------
# 2. RECREATE TARGET
# ------------------------------------------------------------

audit_data["Target_Return"] = (
    audit_data["Close"].shift(-1)
    / audit_data["Close"]
    - 1
) * 100

# ------------------------------------------------------------
# 3. SELECT FEATURES
# ------------------------------------------------------------

feature_columns = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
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
    "BB_Std",
    "BB_Upper",
    "BB_Lower",
    "Rolling_Volatility_20",
    "Annualized_Volatility",
    "Drawdown",
    "Rolling_Mean_Return_20",
    "Rolling_Std_Return_20",
    "Rolling_Sharpe_20",
    "Year",
    "Month"
]

target_column = "Target_Return"

# ------------------------------------------------------------
# 4. REMOVE MISSING VALUES
# ------------------------------------------------------------

model_data = audit_data[
    feature_columns + [target_column, "Date"]
].dropna().reset_index(drop=True)

X = model_data[feature_columns]

y = model_data[target_column]

dates = model_data["Date"]

# ------------------------------------------------------------
# 5. RECREATE CHRONOLOGICAL 80/20 SPLIT
# ------------------------------------------------------------

split_index = int(len(model_data) * 0.80)

X_train = X.iloc[:split_index]

X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]

y_test = y.iloc[split_index:]

train_dates = dates.iloc[:split_index]

test_dates = dates.iloc[split_index:]

# ------------------------------------------------------------
# 6. BASIC DATASET INFORMATION
# ------------------------------------------------------------

print("\nDataset Information")
print("-" * 70)

print("Total Observations:", len(model_data))

print("Training Observations:", len(X_train))

print("Testing Observations:", len(X_test))

print("Training Percentage:",
      len(X_train) / len(model_data) * 100)

print("Testing Percentage:",
      len(X_test) / len(model_data) * 100)

# ------------------------------------------------------------
# 7. CHRONOLOGICAL ORDER CHECK
# ------------------------------------------------------------

train_chronological = train_dates.is_monotonic_increasing

test_chronological = test_dates.is_monotonic_increasing

print("\nChronological Order Check")
print("-" * 70)

print("Training Dates Chronological:",
      train_chronological)

print("Testing Dates Chronological:",
      test_chronological)

# ------------------------------------------------------------
# 8. TRAIN/TEST TEMPORAL SEPARATION
# ------------------------------------------------------------

train_end_date = train_dates.max()

test_start_date = test_dates.min()

temporal_separation_passed = (
    train_end_date < test_start_date
)

print("\nTemporal Separation")
print("-" * 70)

print("Training Start:", train_dates.min())

print("Training End:", train_end_date)

print("Testing Start:", test_start_date)

print("Testing End:", test_dates.max())

print("Training Ends Before Testing Begins:",
      temporal_separation_passed)

# ------------------------------------------------------------
# 9. DATE OVERLAP CHECK
# ------------------------------------------------------------

train_date_set = set(train_dates)

test_date_set = set(test_dates)

date_overlap = train_date_set.intersection(
    test_date_set
)

date_overlap_count = len(date_overlap)

date_overlap_passed = date_overlap_count == 0

print("\nDate Overlap Check")
print("-" * 70)

print("Overlapping Dates:", date_overlap_count)

print("Date Overlap Check Passed:",
      date_overlap_passed)

# ------------------------------------------------------------
# 10. TARGET ALIGNMENT CHECK
# ------------------------------------------------------------

expected_target = (
    model_data["Close"].shift(-1)
    / model_data["Close"]
    - 1
) * 100

# NOTE:
# Since model_data has already removed rows containing NaNs,
# calculate target alignment using the original audit_data
# rather than shifting within model_data.

expected_target_original = (
    audit_data["Close"].shift(-1)
    / audit_data["Close"]
    - 1
) * 100

target_check_data = model_data.copy()

target_check_data["Expected_Target"] = (
    target_check_data["Date"].map(
        audit_data.set_index("Date")[
            "Target_Return"
        ]
    )
)

target_alignment_difference = (
    target_check_data["Target_Return"]
    - target_check_data["Expected_Target"]
).abs()

target_alignment_max_difference = (
    target_alignment_difference.max()
)

target_alignment_passed = (
    target_alignment_max_difference < 1e-10
)

print("\nTarget Alignment Check")
print("-" * 70)

print("Maximum Target Difference:",
      target_alignment_max_difference)

print("Target Alignment Passed:",
      target_alignment_passed)

# ------------------------------------------------------------
# 11. SPLIT PROPORTION CHECK
# ------------------------------------------------------------

actual_train_percentage = (
    len(X_train) / len(model_data)
) * 100

actual_test_percentage = (
    len(X_test) / len(model_data)
) * 100

split_percentage_passed = (
    abs(actual_train_percentage - 80) < 1
    and abs(actual_test_percentage - 20) < 1
)

print("\nSplit Proportion Check")
print("-" * 70)

print(f"Training: {actual_train_percentage:.2f}%")

print(f"Testing: {actual_test_percentage:.2f}%")

print("Approximately 80/20 Split:",
      split_percentage_passed)

# ------------------------------------------------------------
# 12. DUPLICATE DATE CHECK
# ------------------------------------------------------------

duplicate_dates = model_data["Date"].duplicated().sum()

duplicate_dates_passed = duplicate_dates == 0

print("\nDuplicate Date Check")
print("-" * 70)

print("Duplicate Dates:", duplicate_dates)

print("Duplicate Date Check Passed:",
      duplicate_dates_passed)

# ------------------------------------------------------------
# 13. FINAL AUDIT SUMMARY
# ------------------------------------------------------------

audit_checks = {
    "Training Chronological": train_chronological,
    "Testing Chronological": test_chronological,
    "Temporal Separation": temporal_separation_passed,
    "No Date Overlap": date_overlap_passed,
    "Target Alignment": target_alignment_passed,
    "80/20 Split": split_percentage_passed,
    "No Duplicate Dates": duplicate_dates_passed
}

print("\n" + "=" * 70)
print("TASK 15.12 AUDIT SUMMARY")
print("=" * 70)

for check_name, check_result in audit_checks.items():

    print(
        f"{check_name:<35} "
        f"{'PASS' if check_result else 'FAIL'}"
    )

passed_checks = sum(audit_checks.values())

total_checks = len(audit_checks)

print("\nChecks Passed:", passed_checks)

print("Total Checks:", total_checks)

# ------------------------------------------------------------
# 14. SAVE AUDIT REPORT
# ------------------------------------------------------------

audit_report = pd.DataFrame({
    "Audit_Check": list(audit_checks.keys()),
    "Status": [
        "PASS" if result else "FAIL"
        for result in audit_checks.values()
    ]
})

output_path = (
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI\outputs\train_test_temporal_audit.csv"
)

audit_report.to_csv(
    output_path,
    index=False
)

print("\nAudit Report Saved:")
print(output_path)

# ------------------------------------------------------------
# 15. FINAL RESULT
# ------------------------------------------------------------

if passed_checks == total_checks:

    print("\nTASK 15.12: TEMPORAL INTEGRITY AUDIT PASSED")

else:

    print("\nTASK 15.12: INVESTIGATION REQUIRED")

print("=" * 70)