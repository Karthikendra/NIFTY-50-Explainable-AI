import pandas as pd

history = pd.read_csv(
    "outputs/predictions/daily_prediction_history.csv"
)

print("COLUMNS:")
print(history.columns.tolist())

print("\nDATA:")
print(history.to_string(index=False))

# ============================================================
# PHASE 19.9.2 - MARKET DATA AVAILABILITY AUDIT
# ============================================================

import pandas as pd
from pathlib import Path

print("=" * 70)
print("PHASE 19.9.2 - MARKET DATA AVAILABILITY AUDIT")
print("=" * 70)

# 1. LOAD ENGINEERED DATASET

DATA_FILE = Path("data/processed/nifty50_updated_feature_engineered.csv")

df = pd.read_csv(DATA_FILE)

# 2. CONVERT DATE COLUMN

df["Date"] = pd.to_datetime(df["Date"])

# 3. SORT DATA CHRONOLOGICALLY

df = df.sort_values("Date").reset_index(drop=True)

# 4. DISPLAY DATASET INFORMATION

print("\nDataset Information:")
print("-" * 50)

print("Total Records:", len(df))
print("Total Columns:", len(df.columns))

# 5. IDENTIFY DATE RANGE

first_market_date = df["Date"].min()
latest_market_date = df["Date"].max()

print("\nMarket Data Date Range:")
print("First Date:", first_market_date.date())
print("Latest Date:", latest_market_date.date())

# 6. LATEST MARKET OBSERVATION

latest_row = df.iloc[-1]

print("\nLatest Market Observation:")
print("-" * 50)

print("Date:", latest_row["Date"].date())
print("Close:", latest_row["Close"])
print("Open:", latest_row["Open"])
print("High:", latest_row["High"])
print("Low:", latest_row["Low"])
print("Volume:", latest_row["Volume"])

# 7. DISPLAY LAST 10 OBSERVATIONS

print("\nLast 10 Market Observations:")
print("-" * 50)

print(
    df[["Date", "Open", "High", "Low", "Close", "Volume"]]
    .tail(10)
    .to_string(index=False)
)

# 8. CHECK DUPLICATE DATES

duplicate_dates = df["Date"].duplicated().sum()

print("\nDuplicate Date Check:")
print("Duplicate Dates:", duplicate_dates)

# 9. CHECK MISSING DATES

date_difference = df["Date"].diff().dt.days

print("\nDate Gap Analysis:")
print("Largest Calendar Gap:", date_difference.max(), "days")

# 10. FINAL STATUS

print("\n" + "=" * 70)
print("PHASE 19.9.2 COMPLETED")
print("=" * 70)

# ============================================================
# PHASE 19.9 - PREDICTION ACCURACY TRACKING
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 70)
print("PHASE 19.9.3 - ACTUAL RETURN CALCULATION ENGINE")
print("=" * 70)

# ============================================================
# 1. LOAD MARKET DATA
# ============================================================

DATA_FILE = Path("data/processed/nifty50_updated_feature_engineered.csv")

df = pd.read_csv(DATA_FILE)

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date").reset_index(drop=True)

print("\nMarket dataset loaded successfully.")
print("Records:", len(df))
print("Latest Market Date:", df["Date"].max().date())


# ============================================================
# 2. LOAD PREDICTION HISTORY
# ============================================================

PREDICTION_FILE = Path(
    "outputs/predictions/daily_prediction_history.csv"
)

prediction_history = pd.read_csv(PREDICTION_FILE)

print("\nPrediction history loaded successfully.")
print("Prediction Records:", len(prediction_history))


# ============================================================
# 3. STANDARDIZE PREDICTION HISTORY COLUMNS
# ============================================================

# Identify the correct prediction date column

if "Prediction_Date" in prediction_history.columns:
    prediction_history["Prediction_Date"] = pd.to_datetime(
        prediction_history["Prediction_Date"]
    )

# Identify market date column

if "Market_Date" in prediction_history.columns:
    prediction_history["Market_Date"] = pd.to_datetime(
        prediction_history["Market_Date"],
        errors="coerce"
    )


# ============================================================
# 4. PREPARE MARKET DATA FOR ACTUAL RETURN CALCULATION
# ============================================================

market_data = df[["Date", "Close"]].copy()

market_data = market_data.rename(
    columns={
        "Date": "Actual_Market_Date",
        "Close": "Actual_Future_Close"
    }
)

print("\nMarket data prepared.")


# ============================================================
# 5. CREATE ACTUAL RETURN TRACKING STRUCTURE
# ============================================================

accuracy_records = []

for index, prediction in prediction_history.iterrows():

    # --------------------------------------------------------
    # Extract prediction date
    # --------------------------------------------------------

    prediction_date = pd.to_datetime(
        prediction["Prediction_Date"]
    )

    # --------------------------------------------------------
    # Extract reference market date
    # --------------------------------------------------------

    if "Market_Date" in prediction_history.columns:

        market_date = pd.to_datetime(
            prediction["Market_Date"],
            errors="coerce"
        )

    else:

        market_date = pd.NaT

    # --------------------------------------------------------
    # Extract prediction reference close
    # --------------------------------------------------------

    reference_close = np.nan

    if "Actual_Close" in prediction_history.columns:

        reference_close = prediction.get(
            "Actual_Close",
            np.nan
        )

    if pd.isna(reference_close):

        if "Actual_Market_Close" in prediction_history.columns:

            reference_close = prediction.get(
                "Actual_Market_Close",
                np.nan
            )

    # --------------------------------------------------------
    # Extract predicted return
    # --------------------------------------------------------

    predicted_return = np.nan

    if "Predicted_Return_%" in prediction_history.columns:

        predicted_return = prediction.get(
            "Predicted_Return_%",
            np.nan
        )

    if pd.isna(predicted_return):

        if "Predicted_Return_Percentage" in prediction_history.columns:

            predicted_return = prediction.get(
                "Predicted_Return_Percentage",
                np.nan
            )

    # --------------------------------------------------------
    # Find the next available trading observation
    # --------------------------------------------------------

    if pd.notna(market_date):

        future_market_data = market_data[
            market_data["Actual_Market_Date"] > market_date
        ]

    else:

        future_market_data = pd.DataFrame()

    # --------------------------------------------------------
    # Determine actual outcome
    # --------------------------------------------------------

    if len(future_market_data) > 0:

        actual_observation = future_market_data.iloc[0]

        actual_market_date = actual_observation[
            "Actual_Market_Date"
        ]

        actual_future_close = actual_observation[
            "Actual_Future_Close"
        ]

        # ----------------------------------------------------
        # Calculate actual return
        # ----------------------------------------------------

        if (
            pd.notna(reference_close)
            and reference_close != 0
        ):

            actual_return = (
                (actual_future_close - reference_close)
                / reference_close
            ) * 100

        else:

            actual_return = np.nan

    else:

        actual_market_date = pd.NaT

        actual_future_close = np.nan

        actual_return = np.nan


    # ========================================================
    # 6. CALCULATE PREDICTION ERROR
    # ========================================================

    if (
        pd.notna(predicted_return)
        and pd.notna(actual_return)
    ):

        prediction_error = predicted_return - actual_return

        absolute_error = abs(prediction_error)

        # ----------------------------------------------------
        # Direction comparison
        # ----------------------------------------------------

        if predicted_return > 0:

            predicted_direction = "BULLISH"

        elif predicted_return < 0:

            predicted_direction = "BEARISH"

        else:

            predicted_direction = "NEUTRAL"


        if actual_return > 0:

            actual_direction = "BULLISH"

        elif actual_return < 0:

            actual_direction = "BEARISH"

        else:

            actual_direction = "NEUTRAL"


        direction_correct = (
            predicted_direction == actual_direction
        )

    else:

        prediction_error = np.nan

        absolute_error = np.nan

        predicted_direction = None

        actual_direction = None

        direction_correct = None


    # ========================================================
    # 7. SAVE RECORD
    # ========================================================

    accuracy_records.append({

        "Prediction_Date": prediction_date,

        "Market_Date": market_date,

        "Actual_Outcome_Date": actual_market_date,

        "Reference_Close": reference_close,

        "Predicted_Return_%": predicted_return,

        "Actual_Future_Close": actual_future_close,

        "Actual_Return_%": actual_return,

        "Prediction_Error": prediction_error,

        "Absolute_Error": absolute_error,

        "Predicted_Direction": predicted_direction,

        "Actual_Direction": actual_direction,

        "Direction_Correct": direction_correct

    })


# ============================================================
# 8. CREATE ACCURACY DATAFRAME
# ============================================================

accuracy_df = pd.DataFrame(accuracy_records)

print("\nAccuracy calculation completed.")


# ============================================================
# 9. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("PREDICTION VS ACTUAL RESULTS")
print("=" * 70)

print(
    accuracy_df.to_string(index=False)
)


# ============================================================
# 10. DISPLAY VALID AND PENDING PREDICTIONS
# ============================================================

valid_predictions = accuracy_df[
    accuracy_df["Actual_Return_%"].notna()
]

pending_predictions = accuracy_df[
    accuracy_df["Actual_Return_%"].isna()
]

print("\n" + "=" * 70)
print("PREDICTION STATUS")
print("=" * 70)

print("Total Predictions:", len(accuracy_df))

print("Evaluated Predictions:", len(valid_predictions))

print("Pending Predictions:", len(pending_predictions))


# ============================================================
# 11. SAVE ACCURACY RESULTS
# ============================================================

OUTPUT_DIR = Path("outputs/predictions")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

ACCURACY_FILE = OUTPUT_DIR / "prediction_accuracy_tracking.csv"

accuracy_df.to_csv(
    ACCURACY_FILE,
    index=False
)

print("\nAccuracy tracking file saved successfully.")

print("File Location:")
print(ACCURACY_FILE)


# ============================================================
# 12. FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("PHASE 19.9.3 COMPLETED")
print("=" * 70)

# ============================================================
# PHASE 19.9.4 - ACCURACY METRICS ENGINE
# ============================================================

print("\n" + "=" * 70)
print("PHASE 19.9.4 - ACCURACY METRICS ENGINE")
print("=" * 70)


# ============================================================
# 1. IDENTIFY VALID EVALUATED PREDICTIONS
# ============================================================

evaluated_data = accuracy_df[
    accuracy_df["Predicted_Return_%"].notna()
    &
    accuracy_df["Actual_Return_%"].notna()
].copy()

print("\nValid Evaluations Identified:")
print("Evaluated Records:", len(evaluated_data))


# ============================================================
# 2. CHECK WHETHER SUFFICIENT DATA EXISTS
# ============================================================

if len(evaluated_data) == 0:

    print("\nINSUFFICIENT DATA FOR ACCURACY METRICS")

    print(
        "Actual future market returns are not yet available "
        "for the recorded predictions."
    )

    print("\nMetrics cannot currently be calculated:")
    print("MAE: Not Available")
    print("RMSE: Not Available")
    print("Mean Error: Not Available")
    print("Directional Accuracy: Not Available")

    print("\nStatus: WAITING FOR FUTURE MARKET DATA")


else:

    # ========================================================
    # 3. CALCULATE MAE
    # ========================================================

    mae = evaluated_data["Absolute_Error"].mean()


    # ========================================================
    # 4. CALCULATE RMSE
    # ========================================================

    rmse = np.sqrt(
        (
            evaluated_data["Prediction_Error"] ** 2
        ).mean()
    )


    # ========================================================
    # 5. CALCULATE MEAN ERROR
    # ========================================================

    mean_error = evaluated_data["Prediction_Error"].mean()


    # ========================================================
    # 6. CALCULATE DIRECTIONAL ACCURACY
    # ========================================================

    directional_accuracy = (
        evaluated_data["Direction_Correct"]
        .astype(bool)
        .mean()
        * 100
    )


    # ========================================================
    # 7. DISPLAY METRICS
    # ========================================================

    print("\nMODEL ACCURACY METRICS")
    print("-" * 50)

    print(f"Evaluated Predictions: {len(evaluated_data)}")

    print(f"MAE: {mae:.6f}%")

    print(f"RMSE: {rmse:.6f}%")

    print(f"Mean Error: {mean_error:.6f}%")

    print(
        f"Directional Accuracy: "
        f"{directional_accuracy:.2f}%"
    )


    # ========================================================
    # 8. INTERPRET PREDICTION BIAS
    # ========================================================

    print("\nPrediction Bias:")

    if mean_error > 0:

        print(
            "The model tends to overpredict "
            "actual returns."
        )

    elif mean_error < 0:

        print(
            "The model tends to underpredict "
            "actual returns."
        )

    else:

        print(
            "The model has no average prediction bias "
            "in the evaluated sample."
        )


# ============================================================
# 9. SAVE METRICS SUMMARY
# ============================================================

metrics_summary = pd.DataFrame([{

    "Evaluated_Predictions": len(evaluated_data),

    "MAE": (
        evaluated_data["Absolute_Error"].mean()
        if len(evaluated_data) > 0
        else np.nan
    ),

    "RMSE": (
        np.sqrt(
            (
                evaluated_data["Prediction_Error"] ** 2
            ).mean()
        )
        if len(evaluated_data) > 0
        else np.nan
    ),

    "Mean_Error": (
        evaluated_data["Prediction_Error"].mean()
        if len(evaluated_data) > 0
        else np.nan
    ),

    "Directional_Accuracy_%": (
        evaluated_data["Direction_Correct"]
        .astype(bool)
        .mean() * 100
        if len(evaluated_data) > 0
        else np.nan
    )

}])


# ============================================================
# 10. SAVE METRICS
# ============================================================

METRICS_FILE = OUTPUT_DIR / "prediction_accuracy_metrics.csv"

metrics_summary.to_csv(
    METRICS_FILE,
    index=False
)

print("\nMetrics summary saved:")
print(METRICS_FILE)


# ============================================================
# 11. FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("PHASE 19.9.4 COMPLETED")
print("=" * 70)

# ============================================================
# PHASE 19.9.5 - PREDICTION TRACKING DASHBOARD
# ============================================================

print("\n" + "=" * 70)
print("PHASE 19.9.5 - PREDICTION TRACKING DASHBOARD")
print("=" * 70)


# ============================================================
# 1. CREATE DASHBOARD DATA
# ============================================================

dashboard_df = accuracy_df.copy()


# ============================================================
# 2. ADD PREDICTION STATUS
# ============================================================

dashboard_df["Status"] = np.where(
    dashboard_df["Actual_Return_%"].notna(),
    "EVALUATED",
    "PENDING"
)


# ============================================================
# 3. FORMAT DATES
# ============================================================

dashboard_df["Prediction_Date"] = pd.to_datetime(
    dashboard_df["Prediction_Date"]
).dt.strftime("%Y-%m-%d")


dashboard_df["Market_Date"] = pd.to_datetime(
    dashboard_df["Market_Date"],
    errors="coerce"
).dt.strftime("%Y-%m-%d")


dashboard_df["Actual_Outcome_Date"] = pd.to_datetime(
    dashboard_df["Actual_Outcome_Date"],
    errors="coerce"
).dt.strftime("%Y-%m-%d")


# ============================================================
# 4. SELECT DASHBOARD COLUMNS
# ============================================================

dashboard_columns = [

    "Prediction_Date",

    "Market_Date",

    "Actual_Outcome_Date",

    "Reference_Close",

    "Predicted_Return_%",

    "Actual_Return_%",

    "Prediction_Error",

    "Absolute_Error",

    "Predicted_Direction",

    "Actual_Direction",

    "Direction_Correct",

    "Status"

]


dashboard_df = dashboard_df[dashboard_columns]


# ============================================================
# 5. DISPLAY DASHBOARD
# ============================================================

print("\nPREDICTION TRACKING TABLE")
print("-" * 70)

print(
    dashboard_df.to_string(index=False)
)


# ============================================================
# 6. PREDICTION STATUS SUMMARY
# ============================================================

total_predictions = len(dashboard_df)

evaluated_count = (
    dashboard_df["Status"] == "EVALUATED"
).sum()

pending_count = (
    dashboard_df["Status"] == "PENDING"
).sum()


print("\nPREDICTION SUMMARY")
print("-" * 50)

print("Total Predictions:", total_predictions)

print("Evaluated:", evaluated_count)

print("Pending:", pending_count)


# ============================================================
# 7. CALCULATE EVALUATION COMPLETION
# ============================================================

if total_predictions > 0:

    evaluation_completion = (
        evaluated_count / total_predictions
    ) * 100

else:

    evaluation_completion = 0


print(
    f"Evaluation Completion: "
    f"{evaluation_completion:.2f}%"
)


# ============================================================
# 8. SAVE DASHBOARD
# ============================================================

DASHBOARD_FILE = OUTPUT_DIR / "prediction_tracking_dashboard.csv"


dashboard_df.to_csv(
    DASHBOARD_FILE,
    index=False
)


print("\nDashboard saved successfully.")

print("File Location:")
print(DASHBOARD_FILE)


# ============================================================
# 9. FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("PHASE 19.9.5 COMPLETED")
print("=" * 70)

# ============================================================
# PHASE 19.10.1 - VISUAL PREDICTION DASHBOARD
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

print("=" * 70)
print("PHASE 19.10.1 - VISUAL PREDICTION DASHBOARD")
print("=" * 70)


# ============================================================
# 1. DEFINE PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path.cwd()

PREDICTION_DIR = PROJECT_ROOT / "outputs" / "predictions"

SHAP_DIR = PROJECT_ROOT / "outputs" / "daily_shap"

FIGURE_DIR = PROJECT_ROOT / "outputs" / "daily_shap" / "figures"

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. LOAD PREDICTION HISTORY
# ============================================================

PREDICTION_FILE = (
    PREDICTION_DIR / "daily_prediction_history.csv"
)

prediction_history = pd.read_csv(
    PREDICTION_FILE
)

prediction_history["Prediction_Date"] = pd.to_datetime(
    prediction_history["Prediction_Date"]
)

prediction_history = prediction_history.sort_values(
    "Prediction_Date"
)


print("\nPrediction history loaded.")
print("Records:", len(prediction_history))


# ============================================================
# 3. LOAD ACCURACY TRACKING DATA
# ============================================================

ACCURACY_FILE = (
    PREDICTION_DIR / "prediction_accuracy_tracking.csv"
)

accuracy_df = pd.read_csv(
    ACCURACY_FILE
)

print("Accuracy tracking loaded.")


# ============================================================
# 4. LOAD ACCURACY METRICS
# ============================================================

METRICS_FILE = (
    PREDICTION_DIR / "prediction_accuracy_metrics.csv"
)

metrics_df = pd.read_csv(
    METRICS_FILE
)

print("Accuracy metrics loaded.")


# ============================================================
# 5. LOAD LATEST SHAP REPORT
# ============================================================

shap_files = list(
    SHAP_DIR.glob("daily_shap_report_*.csv")
)

if len(shap_files) > 0:

    latest_shap_file = max(
        shap_files,
        key=lambda x: x.stat().st_mtime
    )

    shap_df = pd.read_csv(
        latest_shap_file
    )

    print("\nLatest SHAP report loaded:")
    print(latest_shap_file.name)

else:

    shap_df = pd.DataFrame()

    print("\nNo SHAP report found.")


# ============================================================
# 6. CREATE FIGURE 1 - PREDICTED RETURNS
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    prediction_history["Prediction_Date"],
    prediction_history["Predicted_Return_%"],
    marker="o"
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.title("Daily Predicted Returns")

plt.xlabel("Prediction Date")

plt.ylabel("Predicted Return (%)")

plt.xticks(rotation=45)

plt.tight_layout()


FIGURE_1 = FIGURE_DIR / "predicted_returns.png"

plt.savefig(
    FIGURE_1,
    dpi=300
)

plt.show()

print("\nFigure 1 saved:")
print(FIGURE_1)


# ============================================================
# 7. CREATE FIGURE 2 - PREDICTION STATUS
# ============================================================

evaluated_count = (
    accuracy_df["Actual_Return_%"].notna()
).sum()

pending_count = (
    accuracy_df["Actual_Return_%"].isna()
).sum()

plt.figure(figsize=(8, 6))

plt.bar(
    ["Evaluated", "Pending"],
    [evaluated_count, pending_count]
)

plt.title("Prediction Evaluation Status")

plt.ylabel("Number of Predictions")

plt.tight_layout()


FIGURE_2 = FIGURE_DIR / "prediction_status.png"

plt.savefig(
    FIGURE_2,
    dpi=300
)

plt.show()

print("\nFigure 2 saved:")
print(FIGURE_2)


# ============================================================
# 8. CREATE FIGURE 3 - SHAP FEATURE IMPORTANCE
# ============================================================

if not shap_df.empty:

    if "Absolute_SHAP" in shap_df.columns:

        top_features = shap_df.sort_values(
            "Absolute_SHAP",
            ascending=False
        ).head(10)

        plt.figure(figsize=(12, 7))

        plt.barh(
            top_features["Feature"],
            top_features["Absolute_SHAP"]
        )

        plt.title("Top 10 SHAP Feature Importance")

        plt.xlabel("Absolute SHAP Value")

        plt.gca().invert_yaxis()

        plt.tight_layout()

        FIGURE_3 = FIGURE_DIR / "top_shap_features.png"

        plt.savefig(
            FIGURE_3,
            dpi=300
        )

        plt.show()

        print("\nFigure 3 saved:")
        print(FIGURE_3)

    else:

        print(
            "\nSHAP report does not contain "
            "Absolute_SHAP column."
        )


# ============================================================
# 9. DISPLAY PERFORMANCE SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("MODEL PERFORMANCE SUMMARY")
print("=" * 70)

print("Total Predictions:", len(prediction_history))

print("Evaluated Predictions:", evaluated_count)

print("Pending Predictions:", pending_count)


if len(metrics_df) > 0:

    print("\nAccuracy Metrics:")

    print(
        metrics_df.to_string(
            index=False
        )
    )


# ============================================================
# 10. LATEST PREDICTION SUMMARY
# ============================================================

latest_prediction = prediction_history.iloc[-1]

print("\n" + "=" * 70)
print("LATEST PREDICTION")
print("=" * 70)

print(
    "Prediction Date:",
    latest_prediction["Prediction_Date"].date()
)

print(
    "Predicted Return:",
    latest_prediction["Predicted_Return_%"],
    "%"
)

print(
    "Predicted Direction:",
    latest_prediction["Prediction_Direction"]
)


# ============================================================
# 11. FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("PHASE 19.10.1 COMPLETED")
print("=" * 70)

print("\nDashboard charts saved inside:")

print(FIGURE_DIR)

# ============================================================
# PHASE 19.10.2 - STREAMLIT AI PREDICTION DASHBOARD
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NIFTY 50 AI Prediction Dashboard",
    page_icon="📈",
    layout="wide"
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path.cwd()

OUTPUT_DIR = PROJECT_ROOT / "outputs"

PREDICTION_DIR = OUTPUT_DIR / "predictions"

SHAP_DIR = OUTPUT_DIR / "daily_shap"


# ============================================================
# 3. DASHBOARD HEADER
# ============================================================

st.title("📈 NIFTY 50 AI Prediction Dashboard")

st.markdown(
    """
    ### Explainable AI-Driven Investment Decision Support

    Machine Learning predictions, prediction tracking,
    and SHAP-based model explainability.
    """
)

st.divider()


# ============================================================
# 4. LOAD DATA
# ============================================================

@st.cache_data
def load_prediction_history():

    file_path = (
        PREDICTION_DIR / "daily_prediction_history.csv"
    )

    if file_path.exists():

        df = pd.read_csv(file_path)

        if "Prediction_Date" in df.columns:

            df["Prediction_Date"] = pd.to_datetime(
                df["Prediction_Date"],
                errors="coerce"
            )

        return df

    return pd.DataFrame()


@st.cache_data
def load_accuracy_tracking():

    file_path = (
        PREDICTION_DIR / "prediction_accuracy_tracking.csv"
    )

    if file_path.exists():

        return pd.read_csv(file_path)

    return pd.DataFrame()


@st.cache_data
def load_metrics():

    file_path = (
        PREDICTION_DIR / "prediction_accuracy_metrics.csv"
    )

    if file_path.exists():

        return pd.read_csv(file_path)

    return pd.DataFrame()


prediction_history = load_prediction_history()

accuracy_df = load_accuracy_tracking()

metrics_df = load_metrics()


# ============================================================
# 5. LOAD SHAP DATA
# ============================================================

shap_files = list(
    SHAP_DIR.glob("daily_shap_report_*.csv")
)

shap_df = pd.DataFrame()

if shap_files:

    latest_shap_file = max(
        shap_files,
        key=lambda file: file.stat().st_mtime
    )

    shap_df = pd.read_csv(
        latest_shap_file
    )


# ============================================================
# 6. CHECK DATA AVAILABILITY
# ============================================================

if prediction_history.empty:

    st.error(
        "Prediction history is unavailable. "
        "Run your prediction engine first."
    )

    st.stop()


latest_prediction = prediction_history.iloc[-1]


# ============================================================
# 7. KPI CARDS
# ============================================================

st.subheader("📊 Latest Prediction Overview")


col1, col2, col3, col4 = st.columns(4)


with col1:

    predicted_return = latest_prediction.get(
        "Predicted_Return_%",
        np.nan
    )

    st.metric(
        "Predicted Return",
        f"{predicted_return:.4f}%"
        if pd.notna(predicted_return)
        else "N/A"
    )


with col2:

    predicted_close = latest_prediction.get(
        "Predicted_Next_Close",
        np.nan
    )

    st.metric(
        "Predicted Next Close",
        f"{predicted_close:,.2f}"
        if pd.notna(predicted_close)
        else "N/A"
    )


with col3:

    direction = latest_prediction.get(
        "Prediction_Direction",
        "N/A"
    )

    st.metric(
        "Market Direction",
        direction
    )


with col4:

    market_status = latest_prediction.get(
        "Market_Status",
        "Unknown"
    )

    st.metric(
        "Market Status",
        market_status
    )


# ============================================================
# 8. LATEST PREDICTION DETAILS
# ============================================================

st.divider()

st.subheader("🔮 Latest Model Prediction")


col1, col2 = st.columns(2)


with col1:

    st.write("**Prediction Date:**")

    st.write(
        str(latest_prediction["Prediction_Date"])
    )

    st.write("**Market Data Date:**")

    st.write(
        latest_prediction.get(
            "Market_Date",
            "N/A"
        )
    )


with col2:

    st.write("**Actual Market Close:**")

    actual_close = latest_prediction.get(
        "Actual_Close",
        np.nan
    )

    if pd.notna(actual_close):

        st.write(f"₹{actual_close:,.2f}")

    else:

        st.write("N/A")


    st.write("**Expected Price Change:**")

    price_change = latest_prediction.get(
        "Expected_Price_Change",
        np.nan
    )

    if pd.notna(price_change):

        st.write(f"₹{price_change:,.2f}")

    else:

        st.write("N/A")


# ============================================================
# 9. PREDICTION HISTORY CHART
# ============================================================

st.divider()

st.subheader("📈 Prediction History")


if "Predicted_Return_%" in prediction_history.columns:

    chart_data = prediction_history.copy()

    chart_data = chart_data.sort_values(
        "Prediction_Date"
    )

    chart_data = chart_data.set_index(
        "Prediction_Date"
    )

    st.line_chart(
        chart_data["Predicted_Return_%"]
    )


# ============================================================
# 10. PREDICTION DIRECTION DISTRIBUTION
# ============================================================

st.divider()

st.subheader("📊 Prediction Direction Distribution")


if "Prediction_Direction" in prediction_history.columns:

    direction_counts = (
        prediction_history["Prediction_Direction"]
        .value_counts()
    )

    st.bar_chart(direction_counts)


# ============================================================
# 11. SHAP EXPLAINABILITY
# ============================================================

st.divider()

st.subheader("🧠 Latest Prediction Explainability")


if not shap_df.empty:

    if "Absolute_SHAP" in shap_df.columns:

        top_features = shap_df.sort_values(
            "Absolute_SHAP",
            ascending=False
        ).head(10)

        st.write(
            "Top 10 features influencing the latest prediction:"
        )

        shap_chart = top_features.set_index(
            "Feature"
        )["Absolute_SHAP"]

        st.bar_chart(shap_chart)

        st.dataframe(
            top_features,
            use_container_width=True
        )

    else:

        st.warning(
            "Absolute_SHAP column not found."
        )

else:

    st.warning(
        "SHAP report is not available."
    )


# ============================================================
# 12. ACCURACY TRACKING
# ============================================================

st.divider()

st.subheader("🎯 Prediction Evaluation")


if not accuracy_df.empty:

    total_predictions = len(accuracy_df)

    if "Actual_Return_%" in accuracy_df.columns:

        evaluated_predictions = (
            accuracy_df["Actual_Return_%"].notna().sum()
        )

    else:

        evaluated_predictions = 0


    pending_predictions = (
        total_predictions - evaluated_predictions
    )


    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "Total Predictions",
            total_predictions
        )


    with col2:

        st.metric(
            "Evaluated",
            evaluated_predictions
        )


    with col3:

        st.metric(
            "Pending",
            pending_predictions
        )


else:

    st.info(
        "Prediction evaluation data is not yet available."
    )


# ============================================================
# 13. METRICS TABLE
# ============================================================

if not metrics_df.empty:

    st.subheader("📋 Model Accuracy Metrics")

    st.dataframe(
        metrics_df,
        use_container_width=True
    )


# ============================================================
# 14. COMPLETE PREDICTION HISTORY
# ============================================================

st.divider()

st.subheader("📚 Complete Prediction History")


st.dataframe(
    prediction_history.sort_values(
        "Prediction_Date",
        ascending=False
    ),
    use_container_width=True
)


# ============================================================
# 15. FOOTER
# ============================================================

st.divider()

st.caption(
    """
    Research Dashboard | NIFTY 50 |
    Random Forest | SHAP Explainability

    This dashboard is for research and educational purposes.
    Model predictions are uncertain and should not be considered
    financial advice.
    """
)
# ============================================================
# PHASE 20.4 - PREDICTION INTERPRETATION PANEL
# ============================================================

st.divider()

st.subheader("🧠 AI Prediction Interpretation")

# ------------------------------------------------------------
# 1. INTERPRET PREDICTION DIRECTION
# ------------------------------------------------------------

predicted_return = float(
    latest_prediction["Predicted_Return_Percentage"]
)

predicted_direction = str(
    latest_prediction["Predicted_Direction"]
)

signal_strength = str(
    latest_prediction["Signal_Strength"]
)

tree_agreement = float(
    latest_prediction["Tree_Agreement_Percentage"]
)

if predicted_direction == "BULLISH":

    direction_explanation = (
        "The model predicts a positive return for the next prediction period."
    )

elif predicted_direction == "BEARISH":

    direction_explanation = (
        "The model predicts a negative return for the next prediction period."
    )

else:

    direction_explanation = (
        "The model predicts a relatively neutral market movement."
    )


# ------------------------------------------------------------
# 2. DISPLAY INTERPRETATION
# ------------------------------------------------------------

st.markdown("### 📌 Prediction Summary")

st.info(direction_explanation)

interpretation_col1, interpretation_col2 = st.columns(2)

with interpretation_col1:

    st.markdown("**Predicted Return**")

    st.write(f"{predicted_return:.4f}%")

    st.markdown("**Prediction Direction**")

    st.write(predicted_direction)


with interpretation_col2:

    st.markdown("**Signal Strength**")

    st.write(signal_strength)

    st.markdown("**Tree Agreement**")

    st.write(f"{tree_agreement:.2f}%")


# ------------------------------------------------------------
# 3. SIGNAL CONFIDENCE INTERPRETATION
# ------------------------------------------------------------

st.markdown("### 🎯 Model Signal Interpretation")

if tree_agreement >= 70:

    st.success(
        "The model trees show relatively strong agreement "
        "on the predicted direction."
    )

elif tree_agreement >= 55:

    st.warning(
        "The model shows moderate agreement. "
        "The prediction should be interpreted cautiously."
    )

else:

    st.warning(
        "The model shows weak agreement among its trees. "
        "The prediction is uncertain and should not be "
        "treated as a strong directional signal."
    )


# ------------------------------------------------------------
# 4. RESEARCH DISCLAIMER
# ------------------------------------------------------------

st.markdown("### ⚠️ Important Interpretation")

st.caption(
    "This dashboard presents machine-learning predictions "
    "for research and educational purposes. Predictions are "
    "uncertain, model agreement does not guarantee accuracy, "
    "and SHAP values describe model contributions rather "
    "than causal relationships. This dashboard is not "
    "financial advice."
)

print("PHASE 20.4 COMPLETED")