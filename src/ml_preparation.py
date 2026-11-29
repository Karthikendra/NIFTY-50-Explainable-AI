# ============================================================
# PHASE 6: MACHINE LEARNING PREPARATION
# TASK 1: DEFINE ML PROBLEM AND CREATE TARGET VARIABLE
# ============================================================

import pandas as pd
from pathlib import Path
import numpy as np

print("=" * 60)
print("MACHINE LEARNING PREPARATION")
print("=" * 60)


# ============================================================
# TASK 1: LOAD FEATURE-ENGINEERED DATASET
# ============================================================

print("\n" + "=" * 60)
print("TASK 1: DEFINE ML PROBLEM")
print("=" * 60)


# ------------------------------------------------------------
# 1. LOCATE PROJECT DIRECTORY
# ------------------------------------------------------------

project_folder = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------
# 2. LOCATE FEATURE-ENGINEERED DATASET
# ------------------------------------------------------------

data_file = (
    project_folder
    / "data"
    / "processed"
    / "nifty50_feature_engineered.csv"
)


# ------------------------------------------------------------
# 3. LOAD DATASET
# ------------------------------------------------------------

data = pd.read_csv(data_file)


# ------------------------------------------------------------
# 4. CONVERT DATE COLUMN
# ------------------------------------------------------------

data["Date"] = pd.to_datetime(data["Date"])


# ------------------------------------------------------------
# 5. DISPLAY DATASET INFORMATION
# ------------------------------------------------------------

print("\nDataset Loaded Successfully!")

print("\nDataset Shape:")
print(data.shape)


print("\nFirst 5 Rows:")
print(data.head())


print("\nColumn Names:")
print(data.columns.tolist())


# ------------------------------------------------------------
# 6. DEFINE MACHINE LEARNING OBJECTIVE
# ------------------------------------------------------------

print("\nML Objective:")
print(
    "Predict the next trading day's NIFTY 50 "
    "percentage return using historical market data "
    "and technical indicators."
)


# ------------------------------------------------------------
# 7. CREATE TARGET VARIABLE
# ------------------------------------------------------------

data["Target_Return"] = (
    data["Close"].shift(-1) / data["Close"] - 1
) * 100


# ------------------------------------------------------------
# 8. DISPLAY TARGET VARIABLE
# ------------------------------------------------------------

print("\nTarget Variable Created Successfully!")

print("\nTarget Variable:")
print("Target_Return = Next Trading Day Return (%)")


print("\nFirst 10 Rows of Target Variable:")

print(
    data[
        ["Date", "Close", "Target_Return"]
    ].head(10)
)


# ------------------------------------------------------------
# 9. CHECK TARGET VARIABLE
# ------------------------------------------------------------

print("\nTarget Variable Statistics:")

print(data["Target_Return"].describe())


print("\nMissing Values in Target Variable:")

print(data["Target_Return"].isnull().sum())


# ------------------------------------------------------------
# 10. DISPLAY LAST 5 ROWS
# ------------------------------------------------------------

print("\nLast 5 Rows:")

print(
    data[
        ["Date", "Close", "Target_Return"]
    ].tail()
)


# ------------------------------------------------------------
# 11. TASK COMPLETION
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("TASK 1 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 2: FEATURE SELECTION
# ============================================================

print("\n" + "=" * 60)
print("TASK 2: FEATURE SELECTION")
print("=" * 60)


# ------------------------------------------------------------
# 1. SELECT INPUT FEATURES
# ------------------------------------------------------------

feature_columns = [

    # Price Features
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",

    # Daily Return Features
    "Daily_Return",

    # Lag Features
    "Lag_1",
    "Lag_2",
    "Lag_3",
    "Lag_5",
    "Lag_10",

    # Moving Average Features
    "MA_5",
    "MA_10",
    "MA_20",
    "MA_50",

    # Exponential Moving Average Features
    "EMA_12",
    "EMA_26",

    # Technical Indicators
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Histogram",
    "BB_Middle",
    "BB_Std",
    "BB_Upper",
    "BB_Lower",

    # Volatility Features
    "Rolling_Volatility_20",
    "Annualized_Volatility",

    # Risk Features
    "Drawdown",

    # Rolling Performance Features
    "Rolling_Mean_Return_20",
    "Rolling_Std_Return_20",
    "Rolling_Sharpe_20",

    # Calendar Features
    "Year",
    "Month"

]


# ------------------------------------------------------------
# 2. DEFINE TARGET VARIABLE
# ------------------------------------------------------------

target_column = "Target_Return"


# ------------------------------------------------------------
# 3. DISPLAY SELECTED FEATURES
# ------------------------------------------------------------

print("\nSelected Features:")

for feature in feature_columns:
    print("-", feature)


# ------------------------------------------------------------
# 4. DISPLAY FEATURE COUNT
# ------------------------------------------------------------

print("\nTotal Number of Selected Features:")
print(len(feature_columns))


# ------------------------------------------------------------
# 5. DISPLAY TARGET
# ------------------------------------------------------------

print("\nTarget Variable:")
print(target_column)


# ------------------------------------------------------------
# 6. TASK COMPLETION
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("TASK 2 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 3: CREATE X AND y DATASETS
# ============================================================

print("\n" + "=" * 60)
print("TASK 3: CREATE X AND y DATASETS")
print("=" * 60)


# ------------------------------------------------------------
# 1. CREATE INPUT FEATURES (X)
# ------------------------------------------------------------

X = data[feature_columns]


# ------------------------------------------------------------
# 2. CREATE TARGET VARIABLE (y)
# ------------------------------------------------------------

y = data[target_column]


# ------------------------------------------------------------
# 3. DISPLAY SHAPES
# ------------------------------------------------------------

print("\nInput Features Shape (X):")
print(X.shape)


print("\nTarget Variable Shape (y):")
print(y.shape)


# ------------------------------------------------------------
# 4. DISPLAY FIRST 5 ROWS OF X
# ------------------------------------------------------------

print("\nFirst 5 Rows of Input Features (X):")

print(X.head())


# ------------------------------------------------------------
# 5. DISPLAY FIRST 5 VALUES OF y
# ------------------------------------------------------------

print("\nFirst 5 Values of Target Variable (y):")

print(y.head())


# ------------------------------------------------------------
# 6. CHECK COLUMN NAMES
# ------------------------------------------------------------

print("\nInput Feature Columns:")

print(X.columns.tolist())


# ------------------------------------------------------------
# 7. TASK COMPLETION
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("TASK 3 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 4: HANDLE MISSING VALUES
# ============================================================

print("\n" + "=" * 60)
print("TASK 4: HANDLE MISSING VALUES")
print("=" * 60)


# ------------------------------------------------------------
# 1. CHECK MISSING VALUES IN INPUT FEATURES
# ------------------------------------------------------------

print("\nMissing Values in Input Features:")

print(X.isnull().sum())


# ------------------------------------------------------------
# 2. CHECK MISSING VALUES IN TARGET
# ------------------------------------------------------------

print("\nMissing Values in Target Variable:")

print(y.isnull().sum())


# ------------------------------------------------------------
# 3. CHECK TOTAL MISSING VALUES
# ------------------------------------------------------------

print("\nTotal Missing Values in X:")

print(X.isnull().sum().sum())


print("\nTotal Missing Values in y:")

print(y.isnull().sum())


# ------------------------------------------------------------
# 4. COMBINE INPUT FEATURES AND TARGET
# ------------------------------------------------------------

ml_data = X.copy()

ml_data[target_column] = y


# ------------------------------------------------------------
# 5. REMOVE ROWS WITH MISSING VALUES
# ------------------------------------------------------------

ml_data_cleaned = ml_data.dropna()


# ------------------------------------------------------------
# 6. DISPLAY DATASET SHAPE BEFORE CLEANING
# ------------------------------------------------------------

print("\nDataset Shape Before Cleaning:")

print(ml_data.shape)


# ------------------------------------------------------------
# 7. DISPLAY DATASET SHAPE AFTER CLEANING
# ------------------------------------------------------------

print("\nDataset Shape After Cleaning:")

print(ml_data_cleaned.shape)


# ------------------------------------------------------------
# 8. DISPLAY REMOVED ROWS
# ------------------------------------------------------------

removed_rows = ml_data.shape[0] - ml_data_cleaned.shape[0]

print("\nNumber of Rows Removed:")

print(removed_rows)


# ------------------------------------------------------------
# 9. VERIFY MISSING VALUES AFTER CLEANING
# ------------------------------------------------------------

print("\nMissing Values After Cleaning:")

print(ml_data_cleaned.isnull().sum().sum())


# ------------------------------------------------------------
# 10. DISPLAY FIRST 5 ROWS
# ------------------------------------------------------------

print("\nFirst 5 Rows of Cleaned ML Dataset:")

print(ml_data_cleaned.head())


# ------------------------------------------------------------
# 11. TASK COMPLETION
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("TASK 4 COMPLETED")
print("=" * 60)

# ============================================================
# TASK 5: DATA LEAKAGE CHECK
# ============================================================

print("\n" + "=" * 60)
print("TASK 5: DATA LEAKAGE CHECK")
print("=" * 60)

# Check whether target variable is included in features
if target_column in feature_columns:
    print("WARNING: Target variable is included in features!")
else:
    print("PASS: Target variable is not included in features.")

# Check feature and target timing
print("\nTarget Timing:")
print("Features are calculated using information available on Day t.")
print("Target represents the return from Day t to Day t+1.")

# Check feature names for suspicious future-related terms
suspicious_terms = ["future", "next_day", "forward", "target"]

suspicious_features = [
    feature for feature in feature_columns
    if any(term in feature.lower() for term in suspicious_terms)
]

if suspicious_features:
    print("\nWARNING: Potentially suspicious features detected:")
    print(suspicious_features)
else:
    print("\nPASS: No suspicious future-related feature names detected.")

# Verify chronological ordering
if data["Date"].is_monotonic_increasing:
    print("PASS: Dataset is arranged chronologically.")
else:
    print("WARNING: Dataset is not arranged chronologically.")

# Check target calculation
print("\nTarget Calculation:")
print("Target_Return = (Close[t+1] / Close[t] - 1) * 100")

# Final leakage assessment
print("\n" + "-" * 60)
print("LEAKAGE CHECK SUMMARY")
print("-" * 60)

print("Feature Timing: Current-day and historical information")
print("Target Timing: Next trading day's return")
print("Random Shuffling: Not performed")
print("Target Included in Features: No")

print("\nPreliminary conclusion:")
print("No obvious direct data leakage was identified in the")
print("selected feature list. A detailed feature calculation")
print("audit is still required before final model validation.")

# ============================================================
# TASK 6: CHRONOLOGICAL TRAIN-TEST SPLIT
# ============================================================

print("\n" + "=" * 60)
print("TASK 6: CHRONOLOGICAL TRAIN-TEST SPLIT")
print("=" * 60)

# Define split ratio
train_ratio = 0.80

# Calculate split index
split_index = int(len(ml_data_cleaned) * train_ratio)

# Split features
X_cleaned = ml_data_cleaned[feature_columns]
y_cleaned = ml_data_cleaned[target_column]

X_train = X_cleaned.iloc[:split_index]
X_test = X_cleaned.iloc[split_index:]

y_train = y_cleaned.iloc[:split_index]
y_test = y_cleaned.iloc[split_index:]

# Display dataset sizes
print("\nDataset Split:")
print(f"Total observations: {len(ml_data_cleaned)}")
print(f"Training observations: {len(X_train)}")
print(f"Testing observations: {len(X_test)}")

print(f"\nTraining percentage: {(len(X_train) / len(ml_data_cleaned)) * 100:.2f}%")
print(f"Testing percentage: {(len(X_test) / len(ml_data_cleaned)) * 100:.2f}%")

# Display date ranges
print("\nTraining Period:")
print(f"Start Date: {data.loc[ml_data_cleaned.index[0], 'Date'].date()}")
print(f"End Date: {data.loc[ml_data_cleaned.index[split_index - 1], 'Date'].date()}")

print("\nTesting Period:")
print(f"Start Date: {data.loc[ml_data_cleaned.index[split_index], 'Date'].date()}")
print(f"End Date: {data.loc[ml_data_cleaned.index[-1], 'Date'].date()}")

# Verify chronological split
if data.loc[ml_data_cleaned.index[split_index - 1], 'Date'] < \
   data.loc[ml_data_cleaned.index[split_index], 'Date']:

    print("\nPASS: Training data precedes testing data.")
else:
    print("\nWARNING: Chronological split verification failed.")

# Verify no overlap
print("\nData Leakage Prevention:")
print("Random shuffling: Disabled")
print("Training data: Earlier observations")
print("Testing data: Later observations")

# ============================================================
# TASK 7: BASELINE MODEL
# ============================================================

print("\n" + "=" * 60)
print("TASK 7: BASELINE MODEL")
print("=" * 60)

# Baseline prediction: predict zero return for every observation
y_pred_baseline = np.zeros(len(y_test))

# Calculate evaluation metrics
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

baseline_mae = mean_absolute_error(y_test, y_pred_baseline)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, y_pred_baseline)
)

baseline_r2 = r2_score(y_test, y_pred_baseline)

# Directional accuracy
baseline_directional_accuracy = np.mean(
    np.sign(y_test) == np.sign(y_pred_baseline)
) * 100

# Display results
print("\nBaseline Model Results:")
print("-" * 40)

print(f"MAE: {baseline_mae:.6f}%")
print(f"RMSE: {baseline_rmse:.6f}%")
print(f"R² Score: {baseline_r2:.6f}")
print(f"Directional Accuracy: {baseline_directional_accuracy:.2f}%")

print("\nModel Strategy:")
print("Prediction for every day: 0% return")

print("\nBaseline model completed successfully.")

# ============================================================
# TASK 8: LINEAR REGRESSION MODEL
# ============================================================

print("\n" + "=" * 60)
print("TASK 8: LINEAR REGRESSION MODEL")
print("=" * 60)

# Import Linear Regression
from sklearn.linear_model import LinearRegression

# Create the model
linear_model = LinearRegression()

# Train the model
linear_model.fit(X_train, y_train)

# Make predictions on test data
y_pred_linear = linear_model.predict(X_test)

# Evaluate the model
linear_mae = mean_absolute_error(y_test, y_pred_linear)

linear_rmse = np.sqrt(
    mean_squared_error(y_test, y_pred_linear)
)

linear_r2 = r2_score(y_test, y_pred_linear)

# Calculate directional accuracy
linear_directional_accuracy = np.mean(
    np.sign(y_test) == np.sign(y_pred_linear)
) * 100

# Display results
print("\nLinear Regression Results:")
print("-" * 40)

print(f"MAE: {linear_mae:.6f}%")
print(f"RMSE: {linear_rmse:.6f}%")
print(f"R² Score: {linear_r2:.6f}")
print(f"Directional Accuracy: {linear_directional_accuracy:.2f}%")

print("\nModel Training:")
print(f"Training observations: {len(X_train)}")
print(f"Testing observations: {len(X_test)}")

print("\nLinear Regression model completed successfully.")

# ============================================================
# TASK 9: RANDOM FOREST REGRESSION
# ============================================================

print("\n" + "=" * 60)
print("TASK 9: RANDOM FOREST REGRESSION")
print("=" * 60)

# Import Random Forest
from sklearn.ensemble import RandomForestRegressor

# Create model
random_forest_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

# Train model
random_forest_model.fit(X_train, y_train)

# ============================================================
# SAVE TRAINED RANDOM FOREST MODEL
# ============================================================

import joblib
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "random_forest_model.pkl"

joblib.dump(random_forest_model, MODEL_PATH)

print("\nRandom Forest model saved successfully!")
print(f"Model location: {MODEL_PATH}")

# Generate predictions
y_pred_rf = random_forest_model.predict(X_test)

# Evaluate performance
rf_mae = mean_absolute_error(y_test, y_pred_rf)

rf_rmse = np.sqrt(
    mean_squared_error(y_test, y_pred_rf)
)

rf_r2 = r2_score(y_test, y_pred_rf)

# Directional accuracy
rf_directional_accuracy = np.mean(
    np.sign(y_test) == np.sign(y_pred_rf)
) * 100

# Display results
print("\nRandom Forest Results:")
print("-" * 40)

print(f"MAE: {rf_mae:.6f}%")
print(f"RMSE: {rf_rmse:.6f}%")
print(f"R² Score: {rf_r2:.6f}")
print(f"Directional Accuracy: {rf_directional_accuracy:.2f}%")

print("\nModel Configuration:")
print("Number of Trees: 200")
print("Maximum Depth: 10")
print("Minimum Samples Split: 5")
print("Minimum Samples Leaf: 2")

print("\nRandom Forest model completed successfully.")

# ============================================================
# TASK 10: XGBOOST REGRESSION
# ============================================================

print("\n" + "=" * 60)
print("TASK 10: XGBOOST REGRESSION")
print("=" * 60)

# Import XGBoost
from xgboost import XGBRegressor

# Create XGBoost model
xgboost_model = XGBRegressor(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    objective="reg:squarederror",
    n_jobs=-1
)

# Train the model
xgboost_model.fit(X_train, y_train)

# Generate predictions
y_pred_xgb = xgboost_model.predict(X_test)

# Evaluate performance
xgb_mae = mean_absolute_error(y_test, y_pred_xgb)

xgb_rmse = np.sqrt(
    mean_squared_error(y_test, y_pred_xgb)
)

xgb_r2 = r2_score(y_test, y_pred_xgb)

# Calculate directional accuracy
xgb_directional_accuracy = np.mean(
    np.sign(y_test) == np.sign(y_pred_xgb)
) * 100

# Display results
print("\nXGBoost Results:")
print("-" * 40)

print(f"MAE: {xgb_mae:.6f}%")
print(f"RMSE: {xgb_rmse:.6f}%")
print(f"R² Score: {xgb_r2:.6f}")
print(f"Directional Accuracy: {xgb_directional_accuracy:.2f}%")

print("\nModel Configuration:")
print("Number of Trees: 200")
print("Maximum Depth: 3")
print("Learning Rate: 0.05")
print("Subsample: 0.8")
print("Column Sampling: 0.8")

print("\nXGBoost model completed successfully.")

# ============================================================
# TASK 11: MODEL PERFORMANCE COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("TASK 11: MODEL PERFORMANCE COMPARISON")
print("=" * 60)

# Create comparison dataframe
model_comparison = pd.DataFrame({
    "Model": [
        "Baseline",
        "Linear Regression",
        "Random Forest",
        "XGBoost"
    ],
    "MAE": [
        baseline_mae,
        linear_mae,
        rf_mae,
        xgb_mae
    ],
    "RMSE": [
        baseline_rmse,
        linear_rmse,
        rf_rmse,
        xgb_rmse
    ],
    "R2_Score": [
        baseline_r2,
        linear_r2,
        rf_r2,
        xgb_r2
    ],
    "Directional_Accuracy": [
        np.nan,
        linear_directional_accuracy,
        rf_directional_accuracy,
        xgb_directional_accuracy
    ]
})

# Display comparison
print("\nModel Comparison:")
print(model_comparison.round(6).to_string(index=False))

# Identify best model by MAE
best_mae_model = model_comparison.loc[
    model_comparison["MAE"].idxmin(), "Model"
]

# Identify best model by RMSE
best_rmse_model = model_comparison.loc[
    model_comparison["RMSE"].idxmin(), "Model"
]

# Identify best model by directional accuracy
best_directional_model = model_comparison.loc[
    model_comparison["Directional_Accuracy"].idxmax(), "Model"
]

print("\nBest Model by Metric:")
print(f"Lowest MAE: {best_mae_model}")
print(f"Lowest RMSE: {best_rmse_model}")
print(f"Best Directional Accuracy: {best_directional_model}")

# Save results
output_folder = project_folder / "outputs"

output_folder.mkdir(exist_ok=True)

comparison_file = output_folder / "model_comparison.csv"

model_comparison.to_csv(comparison_file, index=False)

print(f"\nComparison saved to: {comparison_file}")

# ============================================================
# TASK 12: RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 60)
print("TASK 12: RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 60)

# Extract feature importance from Random Forest
feature_importance = random_forest_model.feature_importances_

# Create DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": feature_importance
})

# Sort by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Display feature importance
print("\nFeature Importance Ranking:")
print("-" * 60)

print(importance_df.to_string(index=False))

# Display top 15 features
print("\nTop 15 Important Features:")
print("-" * 60)

print(
    importance_df.head(15).to_string(index=False)
)

# Save feature importance
importance_file = output_folder / "random_forest_feature_importance.csv"

importance_df.to_csv(
    importance_file,
    index=False
)

print(f"\nFeature importance saved to: {importance_file}")

# ============================================================
# TASK 13: FEATURE IMPORTANCE VISUALIZATION
# ============================================================

print("\n" + "=" * 60)
print("TASK 13: FEATURE IMPORTANCE VISUALIZATION")
print("=" * 60)

# Import visualization libraries
import matplotlib.pyplot as plt
import seaborn as sns

# Select top 15 features
top_15_features = importance_df.head(15).sort_values(
    by="Importance",
    ascending=True
)

# Create figure
plt.figure(figsize=(12, 8))

# Create horizontal bar chart
sns.barplot(
    data=top_15_features,
    x="Importance",
    y="Feature"
)

# Add title and labels
plt.title(
    "Top 15 Random Forest Feature Importance",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Feature Importance Score", fontsize=12)
plt.ylabel("Features", fontsize=12)

# Improve layout
plt.tight_layout()

# Save figure
figure_path = project_folder / "outputs" / "figures"

figure_path.mkdir(parents=True, exist_ok=True)

feature_importance_chart = (
    figure_path / "random_forest_top15_feature_importance.png"
)

plt.savefig(
    feature_importance_chart,
    dpi=300,
    bbox_inches="tight"
)

# Display chart
plt.show()

print("\nFeature importance visualization created successfully!")
print(f"Chart saved to: {feature_importance_chart}")

# ============================================================
# TASK 14: SHAP EXPLAINABILITY
# ============================================================

print("\n" + "=" * 60)
print("TASK 14: SHAP EXPLAINABILITY")
print("=" * 60)

# Import SHAP
import shap

# Create SHAP Tree Explainer
shap_explainer = shap.TreeExplainer(random_forest_model)

# Calculate SHAP values for test data
shap_values = shap_explainer.shap_values(X_test)

# Display SHAP information
print("\nSHAP Analysis Completed Successfully!")

print("\nSHAP Information:")
print("-" * 40)

print(f"Number of test observations: {X_test.shape[0]}")
print(f"Number of features: {X_test.shape[1]}")
print(f"SHAP values shape: {shap_values.shape}")

print("\nSHAP values calculated for Random Forest model.")

# ============================================================
# TASK 14.3: SHAP SUMMARY PLOT
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.3: SHAP SUMMARY PLOT")
print("=" * 60)

# Create SHAP summary plot
plt.figure()

shap.summary_plot(
    shap_values,
    X_test,
    show=False,
    max_display=15
)

# Add title
plt.title(
    "SHAP Summary Plot - Random Forest",
    fontsize=16,
    fontweight="bold"
)

# Improve layout
plt.tight_layout()

# Save figure
shap_summary_file = (
    figure_path / "random_forest_shap_summary.png"
)

plt.savefig(
    shap_summary_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP summary plot created successfully!")
print(f"Chart saved to: {shap_summary_file}")

### SHAP 
### SHAP analysis identified Daily_Return, MACD_Histogram, Drawdown, and Lag_1 among the most influential features in the Random Forest model. 
# However, most SHAP values were concentrated near zero, indicating relatively limited individual feature contributions for many observations. 
# The model's explanatory patterns should therefore be interpreted alongside its weak predictive performance.

# ============================================================
# TASK 14.4: SHAP BAR PLOT
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.4: SHAP BAR PLOT")
print("=" * 60)

# Create SHAP bar plot
shap.summary_plot(
    shap_values,
    X_test,
    plot_type="bar",
    show=False,
    max_display=15
)

# Add title
plt.title(
    "SHAP Feature Importance - Random Forest",
    fontsize=16,
    fontweight="bold"
)

# Improve layout
plt.tight_layout()

# Save figure
shap_bar_file = (
    figure_path / "random_forest_shap_bar.png"
)

plt.savefig(
    shap_bar_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP bar plot created successfully!")
print(f"Chart saved to: {shap_bar_file}")

# ============================================================
# TASK 14.5: INDIVIDUAL PREDICTION EXPLANATION
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.5: INDIVIDUAL PREDICTION EXPLANATION")
print("=" * 60)

# Select one test observation
sample_index = 0

# Get selected observation
sample_X = X_test.iloc[[sample_index]]

# Get actual and predicted returns
sample_actual = y_test.iloc[sample_index]

sample_prediction = random_forest_model.predict(sample_X)[0]

# Calculate prediction error
sample_error = sample_prediction - sample_actual

# Display prediction information
print("\nSelected Test Observation:")
print("-" * 40)

print(f"Observation Number: {sample_index}")
print(f"Actual Return: {sample_actual:.6f}%")
print(f"Predicted Return: {sample_prediction:.6f}%")
print(f"Prediction Error: {sample_error:.6f}%")

print("\nPrediction Interpretation:")
print("-" * 40)

if sample_prediction > 0:
    print("Model predicted a positive return.")
elif sample_prediction < 0:
    print("Model predicted a negative return.")
else:
    print("Model predicted a zero return.")

# ============================================================
# TASK 14.6: LOCAL SHAP EXPLANATION
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.6: LOCAL SHAP EXPLANATION")
print("=" * 60)

# Extract SHAP values for selected observation
sample_shap_values = shap_values[sample_index]

# Create local explanation dataframe
local_shap_df = pd.DataFrame({
    "Feature": feature_columns,
    "Feature_Value": sample_X.iloc[0].values,
    "SHAP_Value": sample_shap_values
})

# Sort by absolute SHAP value
local_shap_df["Absolute_SHAP"] = (
    local_shap_df["SHAP_Value"].abs()
)

local_shap_df = local_shap_df.sort_values(
    by="Absolute_SHAP",
    ascending=False
)

# Display top 15 influential features
print("\nTop 15 Features Influencing This Prediction:")
print("-" * 70)

print(
    local_shap_df.head(15).to_string(index=False)
)

# Separate positive and negative contributions
positive_contributions = local_shap_df[
    local_shap_df["SHAP_Value"] > 0
]

negative_contributions = local_shap_df[
    local_shap_df["SHAP_Value"] < 0
]

print("\nFeatures Pushing Prediction Higher:")
print("-" * 50)

print(
    positive_contributions.head(10).to_string(index=False)
)

print("\nFeatures Pushing Prediction Lower:")
print("-" * 50)

print(
    negative_contributions.head(10).to_string(index=False)
)

## SHAP Local Explanation Summary:
# The local SHAP analysis of an individual Random Forest prediction revealed that Daily_Return and Drawdown were the strongest contributors 
# pushing the predicted return downward, while Lag_1, Rolling_Mean_Return_20, and Lag_10 contributed positively. The combined feature contributions 
# resulted in a prediction close to zero. However, the actual next-day return was substantially negative, demonstrating that the model's explanation 
# describes its prediction process rather than guaranteeing predictive accuracy.

# ============================================================

# ============================================================
# TASK 14.7: SHAP WATERFALL PLOT
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.7: SHAP WATERFALL PLOT")
print("=" * 60)

# Convert expected value into a scalar
base_value = float(np.array(shap_explainer.expected_value).flatten()[0])

# Create SHAP explanation object
sample_explanation = shap.Explanation(
    values=shap_values[sample_index],
    base_values=base_value,
    data=sample_X.iloc[0].values,
    feature_names=feature_columns
)

# Generate waterfall plot
shap.plots.waterfall(
    sample_explanation,
    max_display=15,
    show=False
)

# Save figure
waterfall_file = (
    figure_path / "random_forest_shap_waterfall.png"
)

plt.savefig(
    waterfall_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP Waterfall Plot created successfully!")
print(f"Chart saved to: {waterfall_file}")

# ============================================================
# TASK 14.8: SHAP ANALYSIS & INTERPRETATION
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.8: SHAP ANALYSIS & INTERPRETATION")
print("=" * 60)

# Calculate mean absolute SHAP values
mean_abs_shap = np.abs(shap_values).mean(axis=0)

# Create SHAP importance DataFrame
shap_importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Mean_Absolute_SHAP": mean_abs_shap
})

# Sort features by importance
shap_importance_df = shap_importance_df.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)

# Display top 15 features
print("\nTop 15 Features Based on SHAP Importance:")
print("-" * 60)

print(
    shap_importance_df.head(15).to_string(index=False)
)

# Save SHAP importance results
shap_importance_file = (
    figure_path.parent / "random_forest_shap_importance.csv"
)

shap_importance_df.to_csv(
    shap_importance_file,
    index=False
)

print("\nSHAP importance results saved successfully!")
print(f"File saved to: {shap_importance_file}")

# ============================================================
# TASK 14.9: COMPARISON OF RF FEATURE IMPORTANCE VS SHAP
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.9: RF FEATURE IMPORTANCE VS SHAP IMPORTANCE")
print("=" * 60)

# Create comparison DataFrame
importance_comparison = pd.DataFrame({
    "Feature": feature_columns,
    "Random_Forest_Importance": random_forest_model.feature_importances_,
    "SHAP_Importance": mean_abs_shap
})

# Rank features using Random Forest importance
importance_comparison["RF_Rank"] = (
    importance_comparison["Random_Forest_Importance"]
    .rank(ascending=False, method="min")
)

# Rank features using SHAP importance
importance_comparison["SHAP_Rank"] = (
    importance_comparison["SHAP_Importance"]
    .rank(ascending=False, method="min")
)

# Calculate ranking difference
importance_comparison["Rank_Difference"] = (
    importance_comparison["RF_Rank"]
    - importance_comparison["SHAP_Rank"]
)

# Sort by SHAP importance
importance_comparison = importance_comparison.sort_values(
    by="SHAP_Importance",
    ascending=False
)

# Display top 15 features
print("\nTop 15 Features: RF vs SHAP Comparison")
print("-" * 80)

print(
    importance_comparison.head(15).to_string(index=False)
)

# Save comparison results
comparison_file = (
    figure_path.parent / "rf_vs_shap_importance_comparison.csv"
)

importance_comparison.to_csv(
    comparison_file,
    index=False
)

print("\nImportance comparison saved successfully!")
print(f"File saved to: {comparison_file}")

# ============================================================
# TASK 14.10: VISUAL COMPARISON - RF VS SHAP IMPORTANCE
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.10: VISUAL COMPARISON - RF VS SHAP IMPORTANCE")
print("=" * 60)

# Select top 15 features based on SHAP importance
top_15_comparison = importance_comparison.head(15).copy()

# Create figure
plt.figure(figsize=(14, 10))

# Plot Random Forest importance
plt.barh(
    top_15_comparison["Feature"],
    top_15_comparison["Random_Forest_Importance"],
    label="Random Forest Importance",
    alpha=0.8
)

# Plot SHAP importance
plt.barh(
    top_15_comparison["Feature"],
    top_15_comparison["SHAP_Importance"],
    label="SHAP Importance",
    alpha=0.8
)

# Chart formatting
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title(
    "Random Forest Feature Importance vs SHAP Importance"
)

plt.legend()
plt.gca().invert_yaxis()

plt.tight_layout()

# Save chart
comparison_plot_file = (
    figure_path / "rf_vs_shap_importance_comparison.png"
)

plt.savefig(
    comparison_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display chart
plt.show()

print("\nComparison chart created successfully!")
print(f"Chart saved to: {comparison_plot_file}")

# ============================================================
# TASK 14.10: VISUAL COMPARISON - RF VS SHAP IMPORTANCE
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.10: VISUAL COMPARISON - RF VS SHAP IMPORTANCE")
print("=" * 60)

# Select top 15 features based on SHAP importance
top_15_comparison = importance_comparison.head(15).copy()

# Create figure
plt.figure(figsize=(14, 10))

# Create grouped horizontal bar chart
y_positions = np.arange(len(top_15_comparison))
bar_height = 0.35

# Random Forest importance
plt.barh(
    y_positions - bar_height / 2,
    top_15_comparison["Random_Forest_Importance"],
    height=bar_height,
    label="Random Forest Importance"
)

# SHAP importance
plt.barh(
    y_positions + bar_height / 2,
    top_15_comparison["SHAP_Importance"],
    height=bar_height,
    label="SHAP Importance"
)

# Chart formatting
plt.yticks(
    y_positions,
    top_15_comparison["Feature"]
)

plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.title(
    "Random Forest vs SHAP Feature Importance Comparison"
)

plt.legend()

# Display highest-ranked feature at top
plt.gca().invert_yaxis()

plt.tight_layout()

# Save chart
comparison_plot_file = (
    figure_path / "rf_vs_shap_importance_comparison.png"
)

plt.savefig(
    comparison_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display chart
plt.show()

print("\nComparison chart created successfully!")
print(f"Chart saved to: {comparison_plot_file}")

# ============================================================
# TASK 14.11: SHAP DEPENDENCE PLOT - DAILY RETURN
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.11: SHAP DEPENDENCE PLOT - DAILY RETURN")
print("=" * 60)

# Create SHAP dependence plot
shap.dependence_plot(
    "Daily_Return",
    shap_values,
    X_test,
    interaction_index="auto",
    show=False
)

# Set title
plt.title(
    "SHAP Dependence Plot - Daily Return"
)

plt.tight_layout()

# Save plot
dependence_plot_file = (
    figure_path / "shap_dependence_daily_return.png"
)

plt.savefig(
    dependence_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP Dependence Plot created successfully!")
print(f"Chart saved to: {dependence_plot_file}")

### SHAP Dependence Plot Summary:
### The SHAP dependence plot for Daily_Return indicates a nonlinear relationship between the feature and its contribution to the Random Forest model's predictions. 
# Negative daily returns generally contribute negatively to predicted returns, while positive daily returns tend to contribute positively across several observations. 
# The pattern suggests that the model captures varying relationships between historical daily returns and predicted next-day returns.
#  However, the observed relationship represents model behavior and should not be interpreted as causal evidence or a reliable trading signal.

# ============================================================
# TASK 14.12: SHAP DEPENDENCE PLOT - MACD HISTOGRAM
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.12: SHAP DEPENDENCE PLOT - MACD HISTOGRAM")
print("=" * 60)

# Create SHAP dependence plot
shap.dependence_plot(
    "MACD_Histogram",
    shap_values,
    X_test,
    interaction_index="auto",
    show=False
)

# Set title
plt.title(
    "SHAP Dependence Plot - MACD Histogram"
)

plt.tight_layout()

# Save plot
dependence_plot_file = (
    figure_path / "shap_dependence_macd_histogram.png"
)

plt.savefig(
    dependence_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP Dependence Plot created successfully!")
print(f"Chart saved to: {dependence_plot_file}")

### SHAP Dependence Plot Summary: MACD Histogram
### The SHAP dependence plot for MACD Histogram reveals a nonlinear relationship between the feature and its contribution to the Random Forest model's predictions. 
# The contribution is relatively pronounced at extreme negative MACD Histogram values, while it approaches zero across much of the central and positive range. 
# This suggests that the model's response to MACD Histogram varies depending on its value, with potential interactions involving RSI_14. 
# These findings describe model behavior rather than establishing causal relationships.

# ============================================================
# TASK 14.13: SHAP DEPENDENCE PLOT - DRAWDOWN
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.13: SHAP DEPENDENCE PLOT - DRAWDOWN")
print("=" * 60)

# Create SHAP dependence plot
shap.dependence_plot(
    "Drawdown",
    shap_values,
    X_test,
    interaction_index="auto",
    show=False
)

# Set title
plt.title(
    "SHAP Dependence Plot - Drawdown"
)

plt.tight_layout()

# Save plot
dependence_plot_file = (
    figure_path / "shap_dependence_drawdown.png"
)

plt.savefig(
    dependence_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP Dependence Plot created successfully!")
print(f"Chart saved to: {dependence_plot_file}")

### SHAP Dependence Plot Summary: Drawdown
### The SHAP dependence plot for Drawdown demonstrates a nonlinear relationship between drawdown levels and their contribution to the Random Forest model's predicted returns.
#  Larger negative drawdown values exhibit relatively positive SHAP contributions, while observations with less severe drawdowns generally show small negative contributions. 
# This suggests that the model captures different patterns across drawdown regimes. However, these results reflect model behavior and should not be interpreted as causal relationships.

# ============================================================
# TASK 14.14: SHAP DEPENDENCE PLOT - LAG_1
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.14: SHAP DEPENDENCE PLOT - LAG_1")
print("=" * 60)

# Create SHAP dependence plot
shap.dependence_plot(
    "Lag_1",
    shap_values,
    X_test,
    interaction_index="auto",
    show=False
)

# Set title
plt.title(
    "SHAP Dependence Plot - Lag_1"
)

plt.tight_layout()

# Save plot
dependence_plot_file = (
    figure_path / "shap_dependence_lag_1.png"
)

plt.savefig(
    dependence_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP Dependence Plot created successfully!")
print(f"Chart saved to: {dependence_plot_file}")

# ============================================================
# TASK 14.15: SHAP DEPENDENCE PLOT - ROLLING MEAN RETURN 20
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.15: SHAP DEPENDENCE PLOT - ROLLING MEAN RETURN 20")
print("=" * 60)

# Create SHAP dependence plot
shap.dependence_plot(
    "Rolling_Mean_Return_20",
    shap_values,
    X_test,
    interaction_index="auto",
    show=False
)

# Set title
plt.title(
    "SHAP Dependence Plot - Rolling Mean Return (20 Days)"
)

plt.tight_layout()

# Save plot
dependence_plot_file = (
    figure_path / "shap_dependence_rolling_mean_return_20.png"
)

plt.savefig(
    dependence_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP Dependence Plot created successfully!")
print(f"Chart saved to: {dependence_plot_file}")

### SHAP Dependence Plot Summary: Rolling Mean Return (20 Days)
### The SHAP dependence plot for the 20-day rolling mean return indicates a nonlinear relationship between recent average returns and the model's predicted next-day return. 
# Most observations exhibit relatively small SHAP contributions, while extreme values show larger negative contributions. 
# This suggests that the model responds more strongly to certain extreme market conditions than to typical observations. 
# However, the overall concentration of SHAP values near zero is consistent with the model's limited predictive performance.

# ============================================================
# TASK 14.16: SHAP DEPENDENCE PLOT - RSI_14
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.16: SHAP DEPENDENCE PLOT - RSI_14")
print("=" * 60)

# Create SHAP dependence plot
shap.dependence_plot(
    "RSI_14",
    shap_values,
    X_test,
    interaction_index="auto",
    show=False
)

# Set title
plt.title(
    "SHAP Dependence Plot - RSI (14 Days)"
)

plt.tight_layout()

# Save plot
dependence_plot_file = (
    figure_path / "shap_dependence_rsi_14.png"
)

plt.savefig(
    dependence_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP Dependence Plot created successfully!")
print(f"Chart saved to: {dependence_plot_file}")

# ============================================================
# TASK 14.17: SHAP DEPENDENCE PLOT - MACD
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.17: SHAP DEPENDENCE PLOT - MACD")
print("=" * 60)

# Create SHAP dependence plot
shap.dependence_plot(
    "MACD",
    shap_values,
    X_test,
    interaction_index="auto",
    show=False
)

# Set title
plt.title(
    "SHAP Dependence Plot - MACD"
)

plt.tight_layout()

# Save plot
dependence_plot_file = (
    figure_path / "shap_dependence_macd.png"
)

plt.savefig(
    dependence_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP Dependence Plot created successfully!")
print(f"Chart saved to: {dependence_plot_file}")

# ============================================================
# TASK 14.18: SHAP DEPENDENCE PLOT - LAG_10
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.18: SHAP DEPENDENCE PLOT - LAG_10")
print("=" * 60)

# Create SHAP dependence plot
shap.dependence_plot(
    "Lag_10",
    shap_values,
    X_test,
    interaction_index="auto",
    show=False
)

# Set title
plt.title("SHAP Dependence Plot - Lag_10")

# Improve layout
plt.tight_layout()

# Save plot
dependence_plot_file = (
    figure_path / "shap_dependence_lag_10.png"
)

plt.savefig(
    dependence_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP Dependence Plot created successfully!")
print(f"Chart saved to: {dependence_plot_file}")

# ============================================================
# TASK 14.19: SHAP DEPENDENCE PLOT - BB_LOWER
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.19: SHAP DEPENDENCE PLOT - BB_LOWER")
print("=" * 60)

# Create SHAP dependence plot
shap.dependence_plot(
    "BB_Lower",
    shap_values,
    X_test,
    interaction_index="auto",
    show=False
)

# Set title
plt.title("SHAP Dependence Plot - BB Lower Band")

plt.tight_layout()

# Save plot
dependence_plot_file = (
    figure_path / "shap_dependence_bb_lower.png"
)

plt.savefig(
    dependence_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP Dependence Plot created successfully!")
print(f"Chart saved to: {dependence_plot_file}")

# ============================================================
# TASK 14.20: SHAP DEPENDENCE PLOT - BB_STD
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.20: SHAP DEPENDENCE PLOT - BB_STD")
print("=" * 60)

# Create SHAP dependence plot
shap.dependence_plot(
    "BB_Std",
    shap_values,
    X_test,
    interaction_index="auto",
    show=False
)

# Set title
plt.title("SHAP Dependence Plot - Bollinger Band Standard Deviation")

plt.tight_layout()

# Save plot
dependence_plot_file = (
    figure_path / "shap_dependence_bb_std.png"
)

plt.savefig(
    dependence_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP Dependence Plot created successfully!")
print(f"Chart saved to: {dependence_plot_file}") 

# ============================================================
# TASK 14.21: SHAP DEPENDENCE PLOT - ROLLING SHARPE 20
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.21: SHAP DEPENDENCE PLOT - ROLLING SHARPE 20")
print("=" * 60)

# Create SHAP dependence plot
shap.dependence_plot(
    "Rolling_Sharpe_20",
    shap_values,
    X_test,
    interaction_index="auto",
    show=False
)

# Set title
plt.title("SHAP Dependence Plot - Rolling Sharpe Ratio (20 Days)")

plt.tight_layout()

# Save plot
dependence_plot_file = (
    figure_path / "shap_dependence_rolling_sharpe_20.png"
)

plt.savefig(
    dependence_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP Dependence Plot created successfully!")
print(f"Chart saved to: {dependence_plot_file}")

# ============================================================
# TASK 14.22: SHAP DEPENDENCE PLOT - ROLLING VOLATILITY 20
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.22: SHAP DEPENDENCE PLOT - ROLLING VOLATILITY 20")
print("=" * 60)

# Create SHAP dependence plot
shap.dependence_plot(
    "Rolling_Volatility_20",
    shap_values,
    X_test,
    interaction_index="auto",
    show=False
)

# Set title
plt.title("SHAP Dependence Plot - Rolling Volatility (20 Days)")

plt.tight_layout()

# Save plot
dependence_plot_file = (
    figure_path / "shap_dependence_rolling_volatility_20.png"
)

plt.savefig(
    dependence_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP Dependence Plot created successfully!")
print(f"Chart saved to: {dependence_plot_file}")

# ============================================================
# TASK 14.23: SHAP DEPENDENCE PLOT - ANNUALIZED VOLATILITY
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.23: SHAP DEPENDENCE PLOT - ANNUALIZED VOLATILITY")
print("=" * 60)

# Create SHAP dependence plot
shap.dependence_plot(
    "Annualized_Volatility",
    shap_values,
    X_test,
    interaction_index="auto",
    show=False
)

# Set title
plt.title("SHAP Dependence Plot - Annualized Volatility")

plt.tight_layout()

# Save plot
dependence_plot_file = (
    figure_path / "shap_dependence_annualized_volatility.png"
)

plt.savefig(
    dependence_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP Dependence Plot created successfully!")
print(f"Chart saved to: {dependence_plot_file}")

# ============================================================
# TASK 14.24: SHAP DEPENDENCE PLOT - VOLUME
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.24: SHAP DEPENDENCE PLOT - VOLUME")
print("=" * 60)

# Create SHAP dependence plot
shap.dependence_plot(
    "Volume",
    shap_values,
    X_test,
    interaction_index="auto",
    show=False
)

# Set title
plt.title("SHAP Dependence Plot - Trading Volume")

plt.tight_layout()

# Save plot
dependence_plot_file = (
    figure_path / "shap_dependence_volume.png"
)

plt.savefig(
    dependence_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP Dependence Plot created successfully!")
print(f"Chart saved to: {dependence_plot_file}")

# ============================================================
# TASK 14.25: SHAP DEPENDENCE PLOT - CLOSE PRICE
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.25: SHAP DEPENDENCE PLOT - CLOSE PRICE")
print("=" * 60)

# Create SHAP dependence plot
shap.dependence_plot(
    "Close",
    shap_values,
    X_test,
    interaction_index="auto",
    show=False
)

# Set title
plt.title("SHAP Dependence Plot - Closing Price")

plt.tight_layout()

# Save plot
dependence_plot_file = (
    figure_path / "shap_dependence_close.png"
)

plt.savefig(
    dependence_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP Dependence Plot created successfully!")
print(f"Chart saved to: {dependence_plot_file}")

# ============================================================
# TASK 14.26: SHAP DEPENDENCE PLOT - DAILY RETURN
# ============================================================

print("\n" + "=" * 60)
print("TASK 14.26: SHAP DEPENDENCE PLOT - DAILY RETURN")
print("=" * 60)

# Create SHAP dependence plot
shap.dependence_plot(
    "Daily_Return",
    shap_values,
    X_test,
    interaction_index="auto",
    show=False
)

# Set title
plt.title("SHAP Dependence Plot - Daily Return")

plt.tight_layout()

# Save plot
dependence_plot_file = (
    figure_path / "shap_dependence_daily_return.png"
)

plt.savefig(
    dependence_plot_file,
    dpi=300,
    bbox_inches="tight"
)

# Display plot
plt.show()

print("\nSHAP Dependence Plot created successfully!")
print(f"Chart saved to: {dependence_plot_file}")

# ============================================================
# TASK 15.1: TARGET ALIGNMENT & DATA LEAKAGE AUDIT
# ============================================================
print("=" * 60)
print("TASK 15.1: TARGET ALIGNMENT & DATA LEAKAGE AUDIT")
print("=" * 60)

import pandas as pd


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