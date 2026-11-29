import streamlit as st
import pandas as pd
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NIFTY 50 AI Dashboard",
    page_icon="📈",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PREDICTION_FILE = (
    PROJECT_ROOT / "outputs" / "predictions" /
    "daily_prediction_history.csv"
)

SHAP_FILE = (
    PROJECT_ROOT / "outputs" / "daily_shap" /
    "daily_shap_report_2026-11-27.csv"
)

# ============================================================
# HEADER
# ============================================================

st.title("📈 NIFTY 50 AI Prediction Dashboard")

st.markdown("""
### Explainable AI-Driven Investment Decision Support

**Model:** Random Forest | **Explainability:** SHAP
""")

st.divider()



# ============================================================
# LOAD DATA
# ============================================================

if not PREDICTION_FILE.exists():

    st.error("Prediction history file not found.")

    st.stop()

prediction_history = pd.read_csv(PREDICTION_FILE)

# Remove rows without prediction values
valid_predictions = prediction_history.dropna(
    subset=["Predicted_Return_Percentage"]
)

if valid_predictions.empty:

    st.warning("No valid prediction records available.")

    st.stop()

latest_prediction = valid_predictions.iloc[-1]

# ============================================================
# LATEST PREDICTION METRICS
# ============================================================

st.subheader("🎯 Latest Prediction Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Latest Market Close",
        f"₹{latest_prediction['Actual_Market_Close']:,.2f}"
    )

with col2:

    predicted_return = latest_prediction[
        "Predicted_Return_Percentage"
    ]

    st.metric(
        "Predicted Return",
        f"{predicted_return:.4f}%"
    )

with col3:

    predicted_price = latest_prediction[
        "Predicted_Closing_Price"
    ]

    st.metric(
        "Predicted Next Close",
        f"₹{predicted_price:,.2f}"
    )

with col4:

    direction = latest_prediction[
        "Predicted_Direction"
    ]

    if direction == "BULLISH":

        st.metric(
            "Market Direction",
            "🟢 BULLISH"
        )

    elif direction == "BEARISH":

        st.metric(
            "Market Direction",
            "🔴 BEARISH"
        )

    else:

        st.metric(
            "Market Direction",
            "⚪ NEUTRAL"
        )

# ============================================================
# SIGNAL STRENGTH
# ============================================================

st.subheader("📡 Prediction Signal")

signal_strength = latest_prediction.get(
    "Signal_Strength",
    "Not Available"
)

tree_agreement = latest_prediction.get(
    "Tree_Agreement_Percentage",
    None
)

col1, col2 = st.columns(2)

with col1:

    st.info(f"**Signal Strength:** {signal_strength}")

with col2:

    if pd.notna(tree_agreement):

        st.info(
            f"**Tree Agreement:** {tree_agreement:.2f}%"
        )

# ============================================================
# PREDICTION HISTORY & CHART
# ============================================================

st.divider()

st.subheader("📈 Predicted Return Trend")

chart_data = valid_predictions.copy()

chart_data["Prediction_Date"] = pd.to_datetime(
    chart_data["Prediction_Date"]
)

chart_data = chart_data.sort_values("Prediction_Date")

chart_data = chart_data.set_index("Prediction_Date")

st.line_chart(
    chart_data["Predicted_Return_Percentage"],
    y_label="Predicted Return (%)",
    x_label="Prediction Date"
)

st.subheader("📊 Prediction History")

st.dataframe(
    valid_predictions,
    use_container_width=True,
    hide_index=True
)

# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Research and educational purposes only. "
    "Predictions are uncertain and should not be considered financial advice."
)

# ============================================================
# PHASE 20.1 - PREDICTION DATE & MARKET STATUS
# ============================================================

from datetime import datetime

today = datetime.now()

# Determine weekend market status
if today.weekday() == 5:
    market_status = "🔴 MARKET CLOSED - SATURDAY"
elif today.weekday() == 6:
    market_status = "🔴 MARKET CLOSED - SUNDAY"
else:
    market_status = "🟢 WEEKDAY - MARKET STATUS TO BE VERIFIED"

st.subheader("📅 Prediction Information")

info_col1, info_col2, info_col3, info_col4 = st.columns(4)

with info_col1:
    st.metric(
        "Prediction Date",
        today.strftime("%d %B %Y")
    )

with info_col2:
    st.metric(
        "Latest Market Data",
        str(valid_predictions.iloc[-1]["Prediction_Date"])
    )

with info_col3:
    st.metric(
        "Market Status",
        market_status
    )

with info_col4:
    st.metric(
        "Model",
        "Random Forest"
    )

st.divider()

# ============================================================
# PHASE 20.2 - SHAP IMPACT VISUALIZATION
# ============================================================

st.divider()

st.subheader("📊 SHAP Feature Impact Visualization")

if SHAP_FILE.exists():

    shap_df = pd.read_csv(SHAP_FILE)

    # Calculate absolute SHAP importance
    shap_df["Absolute_SHAP"] = shap_df["SHAP_Value"].abs()

    # Sort by importance
    shap_df = shap_df.sort_values(
        by="Absolute_SHAP",
        ascending=True
    )

    # Select top 10 features
    top_10_shap = shap_df.tail(10).copy()

    # Create chart
    st.bar_chart(
        data=top_10_shap,
        x="Feature",
        y="SHAP_Value",
        horizontal=True
    )

    st.caption(
        "Positive SHAP values contribute toward a higher predicted return, "
        "while negative SHAP values contribute toward a lower predicted return."
    )

else:

    st.warning("SHAP data is unavailable for visualization.")

# ============================================================
# PHASE 20.3 - PREDICTION TREND VISUALIZATION
# ============================================================

st.divider()

st.subheader("📈 Predicted Return Trend")

# Prepare prediction history
trend_data = valid_predictions.copy()

# Convert prediction dates
trend_data["Prediction_Date"] = pd.to_datetime(
    trend_data["Prediction_Date"],
    errors="coerce"
)

# Remove invalid dates
trend_data = trend_data.dropna(
    subset=["Prediction_Date"]
)

# Sort chronologically
trend_data = trend_data.sort_values(
    "Prediction_Date"
)

# Check number of available predictions
if len(trend_data) >= 2:

    trend_chart_data = trend_data.set_index(
        "Prediction_Date"
    )[["Predicted_Return_Percentage"]]

    st.line_chart(
        trend_chart_data,
        height=400
    )

    st.caption(
        "This chart displays historical model predictions. "
        "Predicted returns are estimates and are not actual market returns."
    )

elif len(trend_data) == 1:

    st.info(
        "Only one prediction record is available. "
        "A meaningful trend chart will appear after additional daily predictions."
    )

else:

    st.warning(
        "No valid prediction history is available for the trend chart."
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

# ============================================================
# PHASE 20.5 - KPI DASHBOARD CARDS
# ============================================================

st.divider()

st.subheader("📊 Market Prediction KPIs")

required_kpi_columns = [
    "Actual_Market_Close",
    "Predicted_Closing_Price",
    "Predicted_Price_Change",
    "Predicted_Return_Percentage"
]

# Check whether required columns exist
if all(col in prediction_history.columns for col in required_kpi_columns):

    # Select records with valid KPI data
    valid_prediction_history = prediction_history.dropna(
        subset=required_kpi_columns
    )

    if not valid_prediction_history.empty:

        # Get latest valid prediction
        latest_prediction = valid_prediction_history.iloc[-1]

        latest_market_close = float(
            latest_prediction["Actual_Market_Close"]
        )

        predicted_next_close = float(
            latest_prediction["Predicted_Closing_Price"]
        )

        expected_price_change = float(
            latest_prediction["Predicted_Price_Change"]
        )

        predicted_return = float(
            latest_prediction["Predicted_Return_Percentage"]
        )

        kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)

        with kpi_col1:
            st.metric(
                label="Latest NIFTY 50 Close",
                value=f"{latest_market_close:,.2f}"
            )

        with kpi_col2:
            st.metric(
                label="Predicted Next Close",
                value=f"{predicted_next_close:,.2f}"
            )

        with kpi_col3:
            st.metric(
                label="Expected Price Change",
                value=f"{expected_price_change:+,.2f}"
            )

        with kpi_col4:
            st.metric(
                label="Predicted Return",
                value=f"{predicted_return:+.4f}%"
            )

    else:

        st.warning(
            "No valid prediction records are available for KPI display."
        )

else:

    st.error(
        "Required prediction columns are missing from prediction history."
    )

print("PHASE 20.5 - KPI CARDS COMPLETED")

# ============================================================
# PHASE 20.6 - PREDICTION DIRECTION INDICATOR
# ============================================================

st.divider()

st.subheader("🎯 AI Prediction Direction")

if not prediction_history.empty:

    latest_prediction = prediction_history.dropna(
        subset=["Predicted_Return_Percentage"]
    ).iloc[-1]

    predicted_return = float(
        latest_prediction["Predicted_Return_Percentage"]
    )

    prediction_direction = latest_prediction["Predicted_Direction"]

    signal_strength = latest_prediction["Signal_Strength"]

    tree_agreement = latest_prediction["Tree_Agreement_Percentage"]

    # Determine direction display
    if prediction_direction == "BULLISH":

        direction_color = "🟢"
        direction_message = "BULLISH"
        direction_description = (
            "The model predicts a positive return for the next prediction period."
        )

    elif prediction_direction == "BEARISH":

        direction_color = "🔴"
        direction_message = "BEARISH"
        direction_description = (
            "The model predicts a negative return for the next prediction period."
        )

    else:

        direction_color = "🟡"
        direction_message = "NEUTRAL"
        direction_description = (
            "The model predicts little or no directional movement."
        )

    # Display direction
    st.markdown(
        f"""
        <div style="
            padding: 25px;
            border-radius: 12px;
            text-align: center;
            background-color: #262730;
            border: 2px solid #555555;
        ">
            <h1 style="font-size: 50px;">
                {direction_color} {direction_message}
            </h1>
            <h3>Predicted Return: {predicted_return:+.4f}%</h3>
            <p>{direction_description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    direction_col1, direction_col2 = st.columns(2)

    with direction_col1:

        st.metric(
            "Signal Strength",
            signal_strength
        )

    with direction_col2:

        st.metric(
            "Tree Agreement",
            f"{tree_agreement:.2f}%"
        )

    # Signal warning
    if "WEAK" in str(signal_strength).upper():

        st.warning(
            "⚠️ The model signal is weak. "
            "The predicted direction should not be interpreted "
            "as a strong directional signal."
        )

    elif "MODERATE" in str(signal_strength).upper():

        st.info(
            "ℹ️ The model shows moderate signal strength. "
            "Interpret the prediction cautiously."
        )

    else:

        st.success(
            "The model indicates a relatively stronger signal. "
            "However, predictions remain uncertain."
        )

else:

    st.warning("Prediction direction is currently unavailable.")

print("PHASE 20.6 - PREDICTION DIRECTION INDICATOR COMPLETED")

# ============================================================
# PHASE 20.7 - TOP SHAP DRIVERS SUMMARY
# ============================================================

st.divider()

st.subheader("🧠 Top Factors Influencing Today's Prediction")

if SHAP_FILE.exists():

    shap_summary = pd.read_csv(SHAP_FILE)

    # Calculate absolute SHAP impact
    shap_summary["Absolute_SHAP"] = shap_summary["SHAP_Value"].abs()

    # Identify top contributing features
    top_features = shap_summary.sort_values(
        by="Absolute_SHAP",
        ascending=False
    ).head(5)

    # Separate upward and downward contributors
    upward_features = shap_summary[
        shap_summary["SHAP_Value"] > 0
    ].sort_values(
        by="SHAP_Value",
        ascending=False
    ).head(5)

    downward_features = shap_summary[
        shap_summary["SHAP_Value"] < 0
    ].sort_values(
        by="SHAP_Value",
        ascending=True
    ).head(5)

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🔺 Upward Contributors")

        if not upward_features.empty:

            st.dataframe(
                upward_features[
                    ["Feature", "Feature_Value", "SHAP_Value"]
                ].rename(columns={
                    "Feature": "Feature",
                    "Feature_Value": "Current Value",
                    "SHAP_Value": "SHAP Impact"
                }),
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No positive SHAP contributors were identified.")

    with col2:

        st.markdown("### 🔻 Downward Contributors")

        if not downward_features.empty:

            st.dataframe(
                downward_features[
                    ["Feature", "Feature_Value", "SHAP_Value"]
                ].rename(columns={
                    "Feature": "Feature",
                    "Feature_Value": "Current Value",
                    "SHAP_Value": "SHAP Impact"
                }),
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No negative SHAP contributors were identified.")

    st.markdown("### 🏆 Most Influential Features")

    st.dataframe(
        top_features[
            ["Feature", "Feature_Value", "SHAP_Value", "Absolute_SHAP"]
        ].rename(columns={
            "Feature": "Feature",
            "Feature_Value": "Current Value",
            "SHAP_Value": "SHAP Contribution",
            "Absolute_SHAP": "Absolute Impact"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "SHAP values represent the contribution of features to the model's "
        "prediction. They indicate model influence, not causation."
    )

else:

    st.warning("SHAP report is unavailable.")

print("PHASE 20.7 - TOP SHAP DRIVERS SUMMARY COMPLETED")

# ============================================================
# PHASE 20.8 - MODEL CONFIDENCE & RISK INDICATOR
# ============================================================

st.divider()

st.subheader("🛡️ Model Confidence & Risk Assessment")

# ------------------------------------------------------------
# CONFIDENCE INTERPRETATION
# ------------------------------------------------------------

if tree_agreement >= 70:

    confidence_level = "HIGH AGREEMENT"
    confidence_color = "🟢"
    confidence_message = (
        "The model trees show relatively strong agreement. "
        "However, predictions remain uncertain."
    )

elif tree_agreement >= 55:

    confidence_level = "MODERATE AGREEMENT"
    confidence_color = "🟡"
    confidence_message = (
        "The model shows moderate agreement. "
        "The prediction should be interpreted cautiously."
    )

else:

    confidence_level = "LOW AGREEMENT"
    confidence_color = "🔴"
    confidence_message = (
        "The model trees show weak agreement. "
        "The prediction is uncertain and should not be treated "
        "as a strong directional signal."
    )

# ------------------------------------------------------------
# DISPLAY CONFIDENCE METRICS
# ------------------------------------------------------------

risk_col1, risk_col2, risk_col3 = st.columns(3)

with risk_col1:

    st.metric(
        "Tree Agreement",
        f"{tree_agreement:.2f}%"
    )

with risk_col2:

    st.metric(
        "Agreement Level",
        confidence_level
    )

with risk_col3:

    st.metric(
        "Prediction Risk",
        "HIGH" if tree_agreement < 55
        else "MODERATE" if tree_agreement < 70
        else "LOW"
    )

# ------------------------------------------------------------
# CONFIDENCE MESSAGE
# ------------------------------------------------------------

st.markdown(
    f"### {confidence_color} {confidence_level}"
)

st.info(confidence_message)

# ------------------------------------------------------------
# RISK WARNING
# ------------------------------------------------------------

if tree_agreement < 55:

    st.error(
        "⚠️ HIGH UNCERTAINTY: The model has weak tree agreement. "
        "The predicted market direction may not be reliable."
    )

elif tree_agreement < 70:

    st.warning(
        "⚠️ MODERATE UNCERTAINTY: Model agreement is not strong. "
        "Interpret the prediction cautiously."
    )

else:

    st.success(
        "The model demonstrates stronger internal agreement, "
        "but prediction accuracy is not guaranteed."
    )

# ------------------------------------------------------------
# DISCLAIMER
# ------------------------------------------------------------

st.caption(
    "Tree agreement measures internal agreement among model trees. "
    "It is not a calibrated probability of prediction accuracy."
)

print("PHASE 20.8 - MODEL CONFIDENCE & RISK INDICATOR COMPLETED")

# ============================================================
# PHASE 20.9 - DATA FRESHNESS INDICATOR
# ============================================================

st.divider()

st.subheader("🕒 Market Data Freshness")

# Calculate age of latest market data
latest_market_date = pd.to_datetime(latest_prediction["Prediction_Date"])

current_date = pd.Timestamp.today().normalize()

data_age_days = (current_date - latest_market_date.normalize()).days

freshness_col1, freshness_col2, freshness_col3 = st.columns(3)

with freshness_col1:

    st.metric(
        "Latest Market Data",
        latest_market_date.strftime("%d %b %Y")
    )

with freshness_col2:

    st.metric(
        "Data Age",
        f"{data_age_days} calendar days"
    )

with freshness_col3:

    if data_age_days <= 3:

        freshness_status = "🟢 FRESH"

    elif data_age_days <= 7:

        freshness_status = "🟡 DELAYED"

    else:

        freshness_status = "🔴 STALE"

    st.metric(
        "Data Status",
        freshness_status
    )

# ------------------------------------------------------------
# FRESHNESS MESSAGE
# ------------------------------------------------------------

if data_age_days <= 3:

    st.success(
        "Market data is relatively recent."
    )

elif data_age_days <= 7:

    st.warning(
        "Market data is delayed. The prediction is based on "
        "the latest available historical market information."
    )

else:

    st.error(
        "Market data is stale. Predictions should be interpreted "
        "with additional caution until the dataset is updated."
    )

st.caption(
    "Data age is measured in calendar days, not trading days."
)

print("PHASE 20.9 - DATA FRESHNESS INDICATOR COMPLETED")

# ============================================================
# PHASE 20.10 - PREDICTION DATE & MARKET CONTEXT
# ============================================================

st.divider()

st.markdown("## 📅 Prediction & Market Context")

context_col1, context_col2, context_col3 = st.columns(3)

today_date = pd.Timestamp.today().normalize()
today_day = today_date.day_name()

if today_day in ["Saturday", "Sunday"]:
    current_market_status = "🔴 MARKET CLOSED - WEEKEND"
else:
    current_market_status = "🟢 WEEKDAY - MARKET STATUS TO BE VERIFIED"

with context_col1:
    st.metric(
        "Prediction Generated On",
        today_date.strftime("%d %b %Y")
    )

with context_col2:
    st.metric(
        "Market Data Used",
        latest_market_date.strftime("%d %b %Y")
    )

with context_col3:
    st.metric(
        "Prediction Target",
        "Next Trading Session"
    )

st.info(
    f"""
    **Current Market Status:** {current_market_status}

    The model prediction is generated using the latest available
    historical market data dated **{latest_market_date.strftime('%d %b %Y')}**.

    The prediction is intended for the **next trading session**.
    Market dates and prediction dates are different, particularly
    during weekends and market holidays.
    """
)

print("PHASE 20.10 - PREDICTION DATE & MARKET CONTEXT COMPLETED")

# ============================================================
# PHASE 20.11 - PREDICTION HISTORY
# ============================================================

st.divider()

st.markdown("## 📊 Prediction History")

PREDICTION_HISTORY_PATH = (
    PROJECT_ROOT / "outputs" / "predictions" / "daily_prediction_history.csv"
)

if PREDICTION_HISTORY_PATH.exists():

    prediction_history = pd.read_csv(PREDICTION_HISTORY_PATH)

    if not prediction_history.empty:

        prediction_history["Prediction_Date"] = pd.to_datetime(
            prediction_history["Prediction_Date"]
        )

        prediction_history = prediction_history.sort_values(
            "Prediction_Date"
        )

        st.success(
            f"Successfully loaded {len(prediction_history)} prediction records."
        )

        st.markdown("### 📋 Historical Predictions")

        st.dataframe(
            prediction_history,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning("Prediction history file is empty.")

else:

    st.warning("Prediction history file was not found.")

print("PHASE 20.11 - PREDICTION HISTORY COMPLETED")

# ============================================================
# PHASE 20.11.2 - PREDICTED RETURN TREND
# ============================================================

st.markdown("### 📈 Predicted Return Trend")

if (
    PREDICTION_HISTORY_PATH.exists()
    and not prediction_history.empty
):

    valid_predictions = prediction_history.dropna(
        subset=["Predicted_Return_Percentage"]
    ).copy()

    if not valid_predictions.empty:

        valid_predictions["Prediction_Date"] = pd.to_datetime(
            valid_predictions["Prediction_Date"]
        )

        valid_predictions = valid_predictions.sort_values(
            "Prediction_Date"
        )

        trend_data = valid_predictions.set_index(
            "Prediction_Date"
        )["Predicted_Return_Percentage"]

        st.line_chart(
            trend_data,
            height=400
        )

        st.caption(
            "This chart displays actual recorded model predictions. "
            "It does not represent realized market returns."
        )

    else:

        st.info(
            "No valid predicted-return records are available "
            "for the trend chart."
        )

print("PHASE 20.11.2 - PREDICTED RETURN TREND COMPLETED")

# ============================================================
# PHASE 20.12 - PREDICTION HISTORY DATA INTEGRITY
# ============================================================

st.divider()

st.markdown("## 📊 Prediction History")

PREDICTION_HISTORY_PATH = (
    PROJECT_ROOT / "outputs" / "predictions" / "daily_prediction_history.csv"
)

if PREDICTION_HISTORY_PATH.exists():

    prediction_history = pd.read_csv(PREDICTION_HISTORY_PATH)

    if not prediction_history.empty:

        # ----------------------------------------------------
        # 1. NORMALIZE COLUMN NAMES
        # ----------------------------------------------------

        column_mapping = {
            "Prediction_Date": "Prediction_Date",
            "Actual_Market_Close": "Actual_Market_Close",
            "Predicted_Return_Percentage": "Predicted_Return_Percentage",
            "Predicted_Price_Change": "Predicted_Price_Change",
            "Predicted_Closing_Price": "Predicted_Closing_Price",
            "Predicted_Direction": "Predicted_Direction",
            "Tree_Agreement_Percentage": "Tree_Agreement_Percentage",
            "Signal_Strength": "Signal_Strength",
        }

        prediction_history = prediction_history.rename(
            columns=column_mapping
        )

        # ----------------------------------------------------
        # 2. CHECK REQUIRED COLUMNS
        # ----------------------------------------------------

        required_columns = [
            "Prediction_Date",
            "Actual_Market_Close",
            "Predicted_Return_Percentage",
            "Predicted_Price_Change",
            "Predicted_Closing_Price",
            "Predicted_Direction",
            "Tree_Agreement_Percentage",
            "Signal_Strength",
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in prediction_history.columns
        ]

        if missing_columns:

            st.warning(
                f"Missing columns in prediction history: {missing_columns}"
            )

        else:

            # ------------------------------------------------
            # 3. CONVERT DATE
            # ------------------------------------------------

            prediction_history["Prediction_Date"] = pd.to_datetime(
                prediction_history["Prediction_Date"],
                errors="coerce"
            )

            prediction_history = prediction_history.dropna(
                subset=["Prediction_Date"]
            )

            prediction_history = prediction_history.sort_values(
                "Prediction_Date"
            ).reset_index(drop=True)

            # ------------------------------------------------
            # 4. IDENTIFY VALID PREDICTION RECORDS
            # ------------------------------------------------

            valid_predictions = prediction_history.dropna(
                subset=["Predicted_Return_Percentage"]
            ).copy()

# ============================================================
# 5. PREDICTION HISTORY STATISTICS
# ============================================================

st.success(
    f"Successfully loaded {len(prediction_history)} "
    f"prediction records."
)

# Count valid prediction records
total_valid_predictions = len(valid_predictions)

# Direction counts
bullish_count = (
    valid_predictions["Predicted_Direction"]
    .astype(str)
    .str.upper()
    .eq("BULLISH")
    .sum()
)

bearish_count = (
    valid_predictions["Predicted_Direction"]
    .astype(str)
    .str.upper()
    .eq("BEARISH")
    .sum()
)

neutral_count = (
    valid_predictions["Predicted_Direction"]
    .astype(str)
    .str.upper()
    .eq("NEUTRAL")
    .sum()
)

# Average predicted return
if total_valid_predictions > 0:
    average_predicted_return = (
        valid_predictions["Predicted_Return_Percentage"]
        .mean()
    )
else:
    average_predicted_return = 0

# ============================================================
# 6. DISPLAY STATISTICS
# ============================================================

st.markdown("### 📊 Prediction Statistics")

stat_col1, stat_col2, stat_col3, stat_col4, stat_col5 = st.columns(5)

with stat_col1:
    st.metric(
        "Valid Predictions",
        total_valid_predictions
    )

with stat_col2:
    st.metric(
        "🟢 Bullish",
        bullish_count
    )

with stat_col3:
    st.metric(
        "🔴 Bearish",
        bearish_count
    )

with stat_col4:
    st.metric(
        "⚪ Neutral",
        neutral_count
    )

with stat_col5:
    st.metric(
        "Average Predicted Return",
        f"{average_predicted_return:.4f}%"
    )

# ============================================================
# 7. CLEAN HISTORICAL PREDICTIONS TABLE
# ============================================================

st.markdown("### 📋 Valid Historical Predictions")

if not valid_predictions.empty:

    # Create a clean display copy
    display_history = valid_predictions.copy()

    # Format dates
    display_history["Prediction_Date"] = (
        display_history["Prediction_Date"]
        .dt.strftime("%d-%b-%Y")
    )

    # Select relevant columns
    display_columns = [
        "Prediction_Date",
        "Actual_Market_Close",
        "Predicted_Return_Percentage",
        "Predicted_Price_Change",
        "Predicted_Closing_Price",
        "Predicted_Direction",
        "Tree_Agreement_Percentage",
        "Signal_Strength"
    ]

    # Only select columns that exist
    display_columns = [
        column
        for column in display_columns
        if column in display_history.columns
    ]

    st.dataframe(
        display_history[display_columns],
        use_container_width=True,
        hide_index=True
    )

else:

    st.warning("No valid predictions available.")

print("PHASE 20.12 - PREDICTION HISTORY DATA INTEGRITY COMPLETED")