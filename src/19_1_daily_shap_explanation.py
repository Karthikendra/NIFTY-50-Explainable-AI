# ============================================================
# PHASE 19.1 - DATASET AND MODEL FEATURE AUDIT
# ============================================================

import pandas as pd
import joblib
from pathlib import Path
import shap
import numpy as np

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_model.pkl"

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nifty50_updated_feature_engineered.csv"
)

# ============================================================
# 2. LOAD MODEL
# ============================================================

print("=" * 70)
print("PHASE 19.1 - DATASET AND MODEL FEATURE AUDIT")
print("=" * 70)

model = joblib.load(MODEL_PATH)

print("\nMODEL LOADED SUCCESSFULLY")
print(f"Model type: {type(model)}")

# ============================================================
# 3. LOAD DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date").reset_index(drop=True)

print("\nDATASET LOADED SUCCESSFULLY")
print(f"Rows: {len(df)}")
print(f"Latest date: {df['Date'].max().date()}")
print(f"Dataset shape: {df.shape}")

# ============================================================
# 4. DISPLAY DATASET COLUMNS
# ============================================================

print("\n" + "=" * 70)
print("ALL DATASET COLUMNS")
print("=" * 70)

for i, column in enumerate(df.columns, start=1):
    print(f"{i}. {column}")

# ============================================================
# 5. DISPLAY MODEL FEATURES
# ============================================================

print("\n" + "=" * 70)
print("MODEL FEATURE INFORMATION")
print("=" * 70)

print(f"\nModel expected feature count: {model.n_features_in_}")

if hasattr(model, "feature_names_in_"):

    print("\nFeatures stored inside the trained model:")

    for i, feature in enumerate(model.feature_names_in_, start=1):
        print(f"{i}. {feature}")

else:

    print("\nThe model does not store feature names.")

# ============================================================
# 6. FEATURE COMPARISON
# ============================================================

if hasattr(model, "feature_names_in_"):

    model_features = list(model.feature_names_in_)

    missing_features = [
        feature for feature in model_features
        if feature not in df.columns
    ]

    available_features = [
        feature for feature in model_features
        if feature in df.columns
    ]

    print("\n" + "=" * 70)
    print("FEATURE COMPATIBILITY AUDIT")
    print("=" * 70)

    print(f"\nModel features: {len(model_features)}")
    print(f"Available features: {len(available_features)}")
    print(f"Missing features: {len(missing_features)}")

    if missing_features:

        print("\nMISSING FEATURES:")

        for feature in missing_features:
            print(f"- {feature}")

    else:

        print("\nPASS: All model features are available.")

# ============================================================
# 7. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PHASE 19.1 DIAGNOSTIC COMPLETED")
print("=" * 70)  

# ============================================================
# PHASE 19.2 - FIX MISSING DATE FEATURES
# ============================================================

print("\n" + "=" * 70)
print("PHASE 19.2 - ADD MISSING YEAR AND MONTH FEATURES")
print("=" * 70)

# Ensure Date column is in datetime format
df["Date"] = pd.to_datetime(df["Date"])

# Generate Year and Month from Date
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month

print("\nYear feature created successfully.")
print("Month feature created successfully.")

print("\nLatest date:")
print(df["Date"].iloc[-1])

print("\nLatest Year:")
print(df["Year"].iloc[-1])

print("\nLatest Month:")
print(df["Month"].iloc[-1])

print("\n" + "=" * 70)

# ============================================================
# PHASE 19.3 - FINAL FEATURE COMPATIBILITY CHECK
# ============================================================

print("\n" + "=" * 70)
print("PHASE 19.3 - FINAL FEATURE COMPATIBILITY CHECK")
print("=" * 70)

# Refresh available features AFTER adding Year and Month
available_features = list(df.columns)

# Recalculate missing features
missing_features = [
    feature for feature in model_features
    if feature not in available_features
]

print(f"\nModel expected features: {len(model_features)}")
print(f"Dataset available features: {len(available_features)}")
print(f"Missing features: {len(missing_features)}")

if missing_features:

    print("\nMISSING FEATURES:")

    for feature in missing_features:
        print(f"- {feature}")

else:

    print("\nPASS: All model features are available.")

print("=" * 70)

# ============================================================
# PHASE 19.4 - SHAP EXPLAINABILITY
# ============================================================

print("\n" + "=" * 70)
print("PHASE 19.4 - SHAP EXPLAINABILITY")
print("=" * 70)

import shap

# Prepare latest observation using exact model feature order
latest_input = df[model_features].iloc[-1:].copy()

print("\nLatest input shape:")
print(latest_input.shape)

print("\nFeature count:")
print(latest_input.shape[1])

# Validate input
if latest_input.isnull().sum().sum() > 0:
    raise ValueError("Latest input contains missing values.")

if latest_input.shape[1] != len(model_features):
    raise ValueError("Feature count mismatch.")

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer.shap_values(latest_input)

print("\nSHAP values calculated successfully.")

print("\nSHAP output shape:")
print(np.array(shap_values).shape)

print("\nPHASE 19.4 COMPLETED")
print("=" * 70)

# ============================================================
# PHASE 19.5 - GENERATE DAILY SHAP EXPLANATION
# ============================================================

print("\n" + "=" * 70)
print("PHASE 19.5 - DAILY SHAP FEATURE EXPLANATION")
print("=" * 70)

# Convert SHAP values into a flat array
shap_array = np.array(shap_values).flatten()

# Create explanation dataframe
daily_shap_df = pd.DataFrame({
    "Feature": model_features,
    "Feature_Value": latest_input.iloc[0].values,
    "SHAP_Value": shap_array
})

# Absolute SHAP importance
daily_shap_df["Absolute_SHAP"] = daily_shap_df["SHAP_Value"].abs()

# Sort by importance
daily_shap_df = daily_shap_df.sort_values(
    by="Absolute_SHAP",
    ascending=False
)

# Interpretation of SHAP direction
daily_shap_df["Impact"] = daily_shap_df["SHAP_Value"].apply(
    lambda x: "UPWARD" if x > 0 else "DOWNWARD" if x < 0 else "NEUTRAL"
)

print("\nTOP 10 FEATURES INFLUENCING LATEST PREDICTION:")
print("=" * 70)

print(
    daily_shap_df[
        ["Feature", "Feature_Value", "SHAP_Value", "Impact"]
    ].head(10).to_string(index=False)
)

print("\nPHASE 19.5 COMPLETED")
print("=" * 70)

# ============================================================
# PHASE 19.6 - SAVE DAILY SHAP REPORT
# ============================================================

print("\n" + "=" * 70)
print("PHASE 19.6 - SAVE DAILY SHAP REPORT")
print("=" * 70)

# Create output directory
SHAP_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "daily_shap"

SHAP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Get latest market date directly from dataset
latest_date_string = pd.to_datetime(
    df["Date"].iloc[-1]
).strftime("%Y-%m-%d")

# Create report filename
SHAP_REPORT_PATH = (
    SHAP_OUTPUT_DIR /
    f"daily_shap_report_{latest_date_string}.csv"
)

# Save explanation
daily_shap_df.to_csv(SHAP_REPORT_PATH, index=False)

print("\nDaily SHAP report saved successfully!")

print("\nReport location:")
print(SHAP_REPORT_PATH)

print("\nSaved report preview:")
print(
    pd.read_csv(SHAP_REPORT_PATH)
    .head(10)
    .to_string(index=False)
)

print("\nPHASE 19.6 COMPLETED")
print("=" * 70)

# ============================================================
# PHASE 19.7 - DAILY PREDICTION SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PHASE 19.7 - DAILY PREDICTION SUMMARY")
print("=" * 70)

# Latest market information
latest_market_date = pd.to_datetime(df["Date"].iloc[-1])
latest_market_close = float(df["Close"].iloc[-1])

# Prepare model input using the required 33 features
latest_input = df[model_features].iloc[-1:].copy()

# Validate model input
if latest_input.isnull().sum().sum() > 0:
    raise ValueError("Prediction input contains missing values.")

if latest_input.shape[1] != len(model_features):
    raise ValueError("Model feature count mismatch.")

# Generate prediction
predicted_return = float(model.predict(latest_input)[0])

# Calculate predicted next closing price
predicted_next_close = latest_market_close * (
    1 + predicted_return / 100
)

# Calculate expected price change
expected_price_change = predicted_next_close - latest_market_close

# Determine market direction
if predicted_return > 0:
    prediction_direction = "BULLISH"
elif predicted_return < 0:
    prediction_direction = "BEARISH"
else:
    prediction_direction = "NEUTRAL"

# ============================================================
# DISPLAY PREDICTION
# ============================================================

print("\nLATEST MARKET INFORMATION")
print("-" * 70)

print(f"Market Date          : {latest_market_date.date()}")
print(f"Latest Closing Price : {latest_market_close:.2f}")

print("\nDAILY MODEL PREDICTION")
print("-" * 70)

print(f"Predicted Return    : {predicted_return:.4f}%")
print(f"Predicted Next Close: {predicted_next_close:.2f}")
print(f"Expected Price Change: {expected_price_change:.2f}")
print(f"Market Direction    : {prediction_direction}")

print("\nMODEL INTERPRETATION")
print("-" * 70)

print(
    f"The model predicts a {predicted_return:.4f}% "
    "return for the next trading day."
)

print(
    f"The predicted market direction is "
    f"{prediction_direction}."
)

print(
    "The prediction is interpreted using the SHAP "
    "features calculated in Phase 19.5."
)

print("\nPHASE 19.7 COMPLETED")
print("=" * 70)

# ============================================================
# PHASE 19.8 - DAILY PREDICTION HISTORY
# ============================================================

print("\n" + "=" * 70)
print("PHASE 19.8 - SAVE DAILY PREDICTION HISTORY")
print("=" * 70)

# ------------------------------------------------------------
# 1. CREATE OUTPUT DIRECTORY
# ------------------------------------------------------------

PREDICTION_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "predictions"

PREDICTION_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ------------------------------------------------------------
# 2. DEFINE HISTORY FILE
# ------------------------------------------------------------

PREDICTION_HISTORY_FILE = (
    PREDICTION_OUTPUT_DIR / "daily_prediction_history.csv"
)

# ------------------------------------------------------------
# 3. GET PREDICTION DATE AND DAY
# ------------------------------------------------------------

prediction_date = pd.Timestamp.today().normalize()

prediction_day = prediction_date.day_name()

# ------------------------------------------------------------
# 4. IDENTIFY MARKET STATUS
# ------------------------------------------------------------

if prediction_day in ["Saturday", "Sunday"]:

    market_status = "CLOSED - WEEKEND"

else:

    market_status = "WEEKDAY - MARKET STATUS TO BE VERIFIED"

# ------------------------------------------------------------
# 5. GET TOP 3 SHAP FEATURES
# ------------------------------------------------------------

top_3_features = daily_shap_df.head(3)

top_feature_1 = (
    top_3_features.iloc[0]["Feature"]
    if len(top_3_features) >= 1
    else None
)

top_feature_2 = (
    top_3_features.iloc[1]["Feature"]
    if len(top_3_features) >= 2
    else None
)

top_feature_3 = (
    top_3_features.iloc[2]["Feature"]
    if len(top_3_features) >= 3
    else None
)

# ------------------------------------------------------------
# 6. CREATE DAILY RECORD
# ------------------------------------------------------------

prediction_record = pd.DataFrame([{

    "Prediction_Date": prediction_date.strftime("%Y-%m-%d"),

    "Day": prediction_day,

    "Market_Status": market_status,

    "Market_Date": latest_market_date.strftime("%Y-%m-%d"),

    "Actual_Close": latest_market_close,

    "Predicted_Return_%": predicted_return,

    "Predicted_Next_Close": predicted_next_close,

    "Expected_Price_Change": expected_price_change,

    "Prediction_Direction": prediction_direction,

    "Model": "Random Forest",

    "Top_Feature_1": top_feature_1,

    "Top_Feature_2": top_feature_2,

    "Top_Feature_3": top_feature_3

}])

# ------------------------------------------------------------
# 7. LOAD EXISTING HISTORY
# ------------------------------------------------------------

if PREDICTION_HISTORY_FILE.exists():

    prediction_history = pd.read_csv(
        PREDICTION_HISTORY_FILE
    )

    print("\nExisting prediction history loaded.")

else:

    prediction_history = pd.DataFrame()

    print("\nNew prediction history file will be created.")

# ------------------------------------------------------------
# 8. APPEND NEW PREDICTION
# ------------------------------------------------------------

prediction_history = pd.concat(
    [prediction_history, prediction_record],
    ignore_index=True
)

# ------------------------------------------------------------
# 9. REMOVE DUPLICATES BY PREDICTION DATE
# ------------------------------------------------------------

prediction_history = prediction_history.drop_duplicates(
    subset=["Prediction_Date"],
    keep="last"
)

# ------------------------------------------------------------
# 10. SORT CHRONOLOGICALLY
# ------------------------------------------------------------

prediction_history = prediction_history.sort_values(
    by="Prediction_Date"
).reset_index(drop=True)

# ------------------------------------------------------------
# 11. SAVE HISTORY
# ------------------------------------------------------------

prediction_history.to_csv(
    PREDICTION_HISTORY_FILE,
    index=False
)

# ------------------------------------------------------------
# 12. DISPLAY RESULTS
# ------------------------------------------------------------

print("\nPrediction history saved successfully!")

print("\nFile location:")
print(PREDICTION_HISTORY_FILE)

print("\nToday's prediction record:")
print(prediction_record.to_string(index=False))

print("\nRecent prediction history:")
print(
    prediction_history.tail(5).to_string(index=False)
)

print("\nTotal prediction records:")
print(len(prediction_history))

print("\nPHASE 19.8 COMPLETED")
print("=" * 70)