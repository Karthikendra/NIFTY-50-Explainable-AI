# ============================================================
# PHASE 16.1 — MASTER RESULTS CONSOLIDATION
# STEP 1: LOAD AND INSPECT EXISTING RESULTS
# ============================================================

from pathlib import Path
import pandas as pd

# ------------------------------------------------------------
# 1. PROJECT PATH
# ------------------------------------------------------------

PROJECT_ROOT = Path(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI"
)

OUTPUTS_PATH = PROJECT_ROOT / "outputs"

# ------------------------------------------------------------
# 2. FILES TO INSPECT
# ------------------------------------------------------------

files_to_inspect = [
    "model_comparison.csv",
    "benchmark_comparison_audit.csv",
    "independent_metrics_audit.csv",
    "residual_analysis_summary.csv",
    "prediction_distribution_audit.csv",
    "robustness_without_extreme_returns.csv",
    "robustness_prediction_stability.csv",
    "robustness_model_ranking.csv",
    "final_validation_audit_summary.csv",
    "random_forest_feature_importance.csv",
]

# ------------------------------------------------------------
# 3. INSPECT EACH FILE
# ------------------------------------------------------------

print("=" * 80)
print("PHASE 16.1 — MASTER RESULTS FILE INSPECTION")
print("=" * 80)

for file_name in files_to_inspect:

    file_path = OUTPUTS_PATH / file_name

    print("\n" + "-" * 80)
    print(f"FILE: {file_name}")
    print("-" * 80)

    if file_path.exists():

        df = pd.read_csv(file_path)

        print("Status: FOUND")
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")

        print("\nColumn Names:")
        print(df.columns.tolist())

        print("\nPreview:")
        print(df.head(5).to_string(index=False))

    else:

        print("Status: NOT FOUND")

print("\n" + "=" * 80)
print("STEP 1 COMPLETED")
print("=" * 80)

# ============================================================
# PHASE 16.1 — STEP 2
# RESULT FILE AVAILABILITY AUDIT
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.1 — STEP 2: RESULT FILE AVAILABILITY AUDIT")
print("=" * 80)

required_files = {

    "Model Performance":
        "model_comparison.csv",

    "Benchmark Comparison":
        "benchmark_comparison_audit.csv",

    "Independent Metrics":
        "independent_metrics_audit.csv",

    "Residual Analysis":
        "residual_analysis_summary.csv",

    "Prediction Distribution":
        "prediction_distribution_audit.csv",

    "Extreme Prediction Errors":
        "extreme_prediction_errors.csv",

    "Random Forest Feature Importance":
        "random_forest_feature_importance.csv",

    "SHAP Feature Importance":
        "random_forest_shap_importance.csv",

    "Robustness - Extreme Returns":
        "robustness_extreme_returns.csv",

    "Robustness - Without Extreme Returns":
        "robustness_without_extreme_returns.csv",

    "Robustness - Prediction Stability":
        "robustness_prediction_stability.csv",

    "Robustness - Model Ranking":
        "robustness_model_ranking.csv",

    "Final Validation Summary":
        "final_validation_audit_summary.csv",

    "Trading Performance Metrics":
        "trading_performance_metrics_audit.csv"

}

availability_results = []

for category, filename in required_files.items():

    file_path = OUTPUTS_PATH / filename

    exists = file_path.exists()

    if exists:

        df = pd.read_csv(file_path)

        rows = df.shape[0]

        columns = df.shape[1]

        status = "FOUND"

    else:

        rows = None

        columns = None

        status = "MISSING"

    availability_results.append({

        "Category": category,

        "File": filename,

        "Status": status,

        "Rows": rows,

        "Columns": columns

    })

    print(
        f"{category:<40} | "
        f"{status:<8} | "
        f"{filename}"
    )

availability_df = pd.DataFrame(
    availability_results
)

print("\n" + "=" * 80)

print("AVAILABILITY SUMMARY")

print("=" * 80)

print(
    availability_df[
        ["Category", "Status", "Rows", "Columns"]
    ].to_string(index=False)
)

# Save availability audit

availability_path = (
    OUTPUTS_PATH
    / "master_results_file_availability.csv"
)

availability_df.to_csv(
    availability_path,
    index=False
)

print("\nAvailability audit saved:")

print(availability_path)

print("\nSTEP 2 COMPLETED")
print("=" * 80)

# ============================================================
# PHASE 16.1 — STEP 3
# CONSOLIDATE MODEL PERFORMANCE METRICS
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.1 — STEP 3: MODEL PERFORMANCE CONSOLIDATION")
print("=" * 80)

# ------------------------------------------------------------
# 1. LOAD MODEL PERFORMANCE FILE
# ------------------------------------------------------------

model_file = OUTPUTS_PATH / "model_comparison.csv"

model_df = pd.read_csv(model_file)

print("\nOriginal Model Comparison Data:")
print(model_df.to_string(index=False))

print("\nOriginal Columns:")
print(model_df.columns.tolist())

# ------------------------------------------------------------
# 2. LOAD BENCHMARK COMPARISON
# ------------------------------------------------------------

benchmark_file = (
    OUTPUTS_PATH
    / "benchmark_comparison_audit.csv"
)

benchmark_df = pd.read_csv(
    benchmark_file
)

print("\nBenchmark Comparison Data:")
print(benchmark_df.to_string(index=False))

print("\nBenchmark Columns:")
print(benchmark_df.columns.tolist())

# ------------------------------------------------------------
# 3. LOAD INDEPENDENT METRICS
# ------------------------------------------------------------

independent_file = (
    OUTPUTS_PATH
    / "independent_metrics_audit.csv"
)

independent_df = pd.read_csv(
    independent_file
)

print("\nIndependent Metrics Data:")
print(independent_df.to_string(index=False))

print("\nIndependent Metrics Columns:")
print(independent_df.columns.tolist())

# ------------------------------------------------------------
# 4. SAVE RAW CONSOLIDATED INSPECTION
# ------------------------------------------------------------

performance_inspection_path = (
    OUTPUTS_PATH
    / "model_performance_source_inspection.csv"
)

model_df.to_csv(
    performance_inspection_path,
    index=False
)

print("\nSource inspection saved:")
print(performance_inspection_path)

# ------------------------------------------------------------
# 5. COMPLETION MESSAGE
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("STEP 3 COMPLETED")
print("=" * 80)

print(
    "Model performance sources have been loaded and inspected."
)

print(
    "We will standardize column names in the next step "
    "after reviewing the actual output."
)

print("=" * 80)

# ============================================================
# PHASE 16.1 — STEP 4
# FEATURE IMPORTANCE & SHAP CONSOLIDATION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.1 — STEP 4: FEATURE IMPORTANCE & SHAP CONSOLIDATION")
print("=" * 80)

# ------------------------------------------------------------
# 1. LOAD RANDOM FOREST FEATURE IMPORTANCE
# ------------------------------------------------------------

rf_importance_file = (
    OUTPUTS_PATH
    / "random_forest_feature_importance.csv"
)

rf_importance_df = pd.read_csv(
    rf_importance_file
)

print("\nRandom Forest Feature Importance:")
print(rf_importance_df.head(10).to_string(index=False))

print("\nRF Columns:")
print(rf_importance_df.columns.tolist())


# ------------------------------------------------------------
# 2. LOAD SHAP FEATURE IMPORTANCE
# ------------------------------------------------------------

shap_importance_file = (
    OUTPUTS_PATH
    / "random_forest_shap_importance.csv"
)

shap_importance_df = pd.read_csv(
    shap_importance_file
)

print("\nSHAP Feature Importance:")
print(shap_importance_df.head(10).to_string(index=False))

print("\nSHAP Columns:")
print(shap_importance_df.columns.tolist())


# ------------------------------------------------------------
# 3. STANDARDIZE COLUMN NAMES
# ------------------------------------------------------------

rf_importance_df.columns = (
    rf_importance_df.columns.str.strip()
)

shap_importance_df.columns = (
    shap_importance_df.columns.str.strip()
)


# ------------------------------------------------------------
# 4. DISPLAY COMPLETE DATA
# ------------------------------------------------------------

print("\nComplete Random Forest Importance:")
print(rf_importance_df.to_string(index=False))

print("\nComplete SHAP Importance:")
print(shap_importance_df.to_string(index=False))


# ------------------------------------------------------------
# 5. SAVE SOURCE INSPECTION FILES
# ------------------------------------------------------------

rf_source_path = (
    OUTPUTS_PATH
    / "rf_importance_source_inspection.csv"
)

shap_source_path = (
    OUTPUTS_PATH
    / "shap_importance_source_inspection.csv"
)

rf_importance_df.to_csv(
    rf_source_path,
    index=False
)

shap_importance_df.to_csv(
    shap_source_path,
    index=False
)


# ------------------------------------------------------------
# 6. COMPLETION
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("STEP 4 COMPLETED")
print("=" * 80)

print("Feature importance sources loaded successfully.")
print("Column structures have been inspected.")

print("\nFiles Saved:")
print(rf_source_path)
print(shap_source_path)

print("=" * 80)

# ============================================================
# PHASE 16.1 — STEP 5
# RESIDUAL ANALYSIS CONSOLIDATION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.1 — STEP 5: RESIDUAL ANALYSIS CONSOLIDATION")
print("=" * 80)

# ------------------------------------------------------------
# 1. LOAD RESIDUAL ANALYSIS SUMMARY
# ------------------------------------------------------------

residual_file = (
    OUTPUTS_PATH
    / "residual_analysis_summary.csv"
)

residual_df = pd.read_csv(residual_file)

print("\nResidual Analysis Summary:")
print(residual_df.to_string(index=False))

print("\nResidual Columns:")
print(residual_df.columns.tolist())


# ------------------------------------------------------------
# 2. LOAD MODEL RESIDUALS DATASET
# ------------------------------------------------------------

model_residuals_file = (
    OUTPUTS_PATH
    / "model_residuals_audit.csv"
)

model_residuals_df = pd.read_csv(
    model_residuals_file
)

print("\nModel Residual Dataset:")
print(model_residuals_df.head().to_string(index=False))

print("\nResidual Dataset Columns:")
print(model_residuals_df.columns.tolist())


# ------------------------------------------------------------
# 3. SAVE SOURCE INSPECTION FILES
# ------------------------------------------------------------

residual_source_path = (
    OUTPUTS_PATH
    / "residual_summary_source_inspection.csv"
)

residual_dataset_source_path = (
    OUTPUTS_PATH
    / "model_residuals_source_inspection.csv"
)

residual_df.to_csv(
    residual_source_path,
    index=False
)

model_residuals_df.head(100).to_csv(
    residual_dataset_source_path,
    index=False
)


# ------------------------------------------------------------
# 4. COMPLETION
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("STEP 5 COMPLETED")
print("=" * 80)

print("Residual analysis files loaded successfully.")
print("Column structures have been inspected.")

print("\nFiles Saved:")
print(residual_source_path)
print(residual_dataset_source_path)

print("=" * 80)

# ============================================================
# PHASE 16.1 — STEP 6
# PREDICTION DISTRIBUTION CONSOLIDATION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.1 — STEP 6: PREDICTION DISTRIBUTION CONSOLIDATION")
print("=" * 80)

# ------------------------------------------------------------
# 1. LOAD PREDICTION DISTRIBUTION AUDIT
# ------------------------------------------------------------

prediction_distribution_file = (
    OUTPUTS_PATH
    / "prediction_distribution_audit.csv"
)

prediction_distribution_df = pd.read_csv(
    prediction_distribution_file
)

print("\nPrediction Distribution Summary:")
print(prediction_distribution_df.to_string(index=False))

print("\nColumns:")
print(prediction_distribution_df.columns.tolist())


# ------------------------------------------------------------
# 2. LOAD EXTREME PREDICTION ERRORS
# ------------------------------------------------------------

extreme_errors_file = (
    OUTPUTS_PATH
    / "extreme_prediction_errors.csv"
)

extreme_errors_df = pd.read_csv(
    extreme_errors_file
)

print("\nExtreme Prediction Errors:")
print(extreme_errors_df.head(10).to_string(index=False))

print("\nExtreme Error Columns:")
print(extreme_errors_df.columns.tolist())


# ------------------------------------------------------------
# 3. SAVE SOURCE INSPECTION FILES
# ------------------------------------------------------------

prediction_distribution_source_path = (
    OUTPUTS_PATH
    / "prediction_distribution_source_inspection.csv"
)

extreme_errors_source_path = (
    OUTPUTS_PATH
    / "extreme_errors_source_inspection.csv"
)

prediction_distribution_df.to_csv(
    prediction_distribution_source_path,
    index=False
)

extreme_errors_df.head(100).to_csv(
    extreme_errors_source_path,
    index=False
)


# ------------------------------------------------------------
# 4. COMPLETION
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("STEP 6 COMPLETED")
print("=" * 80)

print("Prediction distribution files loaded successfully.")
print("Column structures have been inspected.")

print("\nFiles Saved:")
print(prediction_distribution_source_path)
print(extreme_errors_source_path)

print("=" * 80)

# ============================================================
# PHASE 16.1 — STEP 7
# ROBUSTNESS ANALYSIS CONSOLIDATION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.1 — STEP 7: ROBUSTNESS ANALYSIS CONSOLIDATION")
print("=" * 80)

# ------------------------------------------------------------
# 1. ROBUSTNESS FILES
# ------------------------------------------------------------

robustness_files = {
    "Market Conditions": "robustness_market_conditions.csv",
    "Extreme Returns": "robustness_extreme_returns.csv",
    "Without Extreme Returns": "robustness_without_extreme_returns.csv",
    "Prediction Stability": "robustness_prediction_stability.csv",
    "Model Ranking": "robustness_model_ranking.csv"
}

robustness_results = {}

# ------------------------------------------------------------
# 2. LOAD AND INSPECT EACH FILE
# ------------------------------------------------------------

for category, file_name in robustness_files.items():

    file_path = OUTPUTS_PATH / file_name

    print("\n" + "=" * 80)
    print(f"CATEGORY: {category}")
    print(f"FILE: {file_name}")
    print("=" * 80)

    if file_path.exists():

        df = pd.read_csv(file_path)

        robustness_results[category] = df

        print("STATUS: FOUND")
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")
        print(f"Column Names: {df.columns.tolist()}")

        print("\nPreview:")
        print(df.head(10).to_string(index=False))

    else:

        print("STATUS: NOT FOUND")


# ------------------------------------------------------------
# 3. SAVE ROBUSTNESS SOURCE INSPECTION
# ------------------------------------------------------------

for category, df in robustness_results.items():

    safe_name = (
        category.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    inspection_path = (
        OUTPUTS_PATH
        / f"{safe_name}_source_inspection.csv"
    )

    df.to_csv(
        inspection_path,
        index=False
    )

    print(f"\nSaved: {inspection_path}")


# ------------------------------------------------------------
# 4. COMPLETION
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("STEP 7 COMPLETED")
print("=" * 80)

print(
    f"Robustness categories successfully inspected: "
    f"{len(robustness_results)}"
)

print("=" * 80)

# ============================================================
# PHASE 16.1 — STEP 8
# MASTER RESULTS CONSOLIDATION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.1 — STEP 8: MASTER RESULTS CONSOLIDATION")
print("=" * 80)

import pandas as pd
from pathlib import Path

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI"
)

OUTPUTS_PATH = PROJECT_ROOT / "outputs"

# ============================================================
# 2. LOAD MAIN RESULT FILES
# ============================================================

files_to_load = {
    "model_comparison": "model_comparison.csv",
    "benchmark_comparison": "benchmark_comparison_audit.csv",
    "independent_metrics": "independent_metrics_audit.csv",
    "rf_importance": "random_forest_feature_importance.csv",
    "shap_importance": "random_forest_shap_importance.csv",
    "residual_summary": "residual_analysis_summary.csv",
    "prediction_distribution": "prediction_distribution_audit.csv",
    "extreme_errors": "extreme_prediction_errors.csv",
    "robustness_extreme_returns": "robustness_extreme_returns.csv",
    "robustness_without_extreme_returns": "robustness_without_extreme_returns.csv",
    "robustness_prediction_stability": "robustness_prediction_stability.csv",
    "robustness_model_ranking": "robustness_model_ranking.csv",
    "final_validation": "final_validation_audit_summary.csv"
}

loaded_results = {}

print("\n" + "=" * 80)
print("MASTER RESULTS FILE LOADING")
print("=" * 80)

for category, filename in files_to_load.items():

    file_path = OUTPUTS_PATH / filename

    if file_path.exists():

        df = pd.read_csv(file_path)

        loaded_results[category] = df

        print(
            f"{category:<35} | FOUND | "
            f"{df.shape[0]} rows | {df.shape[1]} columns"
        )

    else:

        print(
            f"{category:<35} | NOT FOUND | {filename}"
        )

# ============================================================
# 3. CREATE MASTER RESULTS INVENTORY
# ============================================================

inventory_records = []

for category, df in loaded_results.items():

    inventory_records.append({
        "Category": category,
        "Rows": df.shape[0],
        "Columns": df.shape[1],
        "Status": "FOUND"
    })

master_inventory_df = pd.DataFrame(inventory_records)

print("\n" + "=" * 80)
print("MASTER RESULTS INVENTORY")
print("=" * 80)

print(master_inventory_df.to_string(index=False))

# ============================================================
# 4. CONSOLIDATE MODEL PERFORMANCE
# ============================================================

performance_sources = []

if "model_comparison" in loaded_results:

    performance_sources.append(
        loaded_results["model_comparison"]
    )

if "independent_metrics" in loaded_results:

    performance_sources.append(
        loaded_results["independent_metrics"]
    )

if performance_sources:

    performance_df = pd.concat(
        performance_sources,
        ignore_index=True
    )

    performance_df = performance_df.drop_duplicates()

    print("\n" + "=" * 80)
    print("CONSOLIDATED MODEL PERFORMANCE")
    print("=" * 80)

    print(performance_df.to_string(index=False))

else:

    performance_df = pd.DataFrame()

# ============================================================
# 5. CONSOLIDATE FEATURE IMPORTANCE
# ============================================================

feature_importance_records = []

if "rf_importance" in loaded_results:

    rf_df = loaded_results["rf_importance"].copy()

    for _, row in rf_df.iterrows():

        feature_importance_records.append({
            "Feature": row["Feature"],
            "RF_Importance": row["Importance"],
            "SHAP_Importance": None
        })

if "shap_importance" in loaded_results:

    shap_df = loaded_results["shap_importance"].copy()

    for _, row in shap_df.iterrows():

        feature_importance_records.append({
            "Feature": row["Feature"],
            "RF_Importance": None,
            "SHAP_Importance": row["Mean_Absolute_SHAP"]
        })

feature_importance_df = pd.DataFrame(
    feature_importance_records
)

if not feature_importance_df.empty:

    feature_importance_df = (
        feature_importance_df
        .groupby("Feature", as_index=False)
        .agg({
            "RF_Importance": "max",
            "SHAP_Importance": "max"
        })
    )

    feature_importance_df = (
        feature_importance_df
        .sort_values(
            "SHAP_Importance",
            ascending=False
        )
    )

    print("\n" + "=" * 80)
    print("CONSOLIDATED FEATURE IMPORTANCE")
    print("=" * 80)

    print(
        feature_importance_df.head(15)
        .to_string(index=False)
    )

# ============================================================
# 6. CONSOLIDATE ROBUSTNESS RESULTS
# ============================================================

robustness_records = []

robustness_categories = [
    "robustness_extreme_returns",
    "robustness_without_extreme_returns",
    "robustness_prediction_stability",
    "robustness_model_ranking"
]

for category in robustness_categories:

    if category in loaded_results:

        df = loaded_results[category].copy()

        df["Robustness_Category"] = category

        robustness_records.append(df)

if robustness_records:

    robustness_df = pd.concat(
        robustness_records,
        ignore_index=True,
        sort=False
    )

    print("\n" + "=" * 80)
    print("ROBUSTNESS RESULTS CONSOLIDATION")
    print("=" * 80)

    print(
        f"Total robustness records: "
        f"{len(robustness_df)}"
    )

    print(
        f"Columns: "
        f"{robustness_df.columns.tolist()}"
    )

else:

    robustness_df = pd.DataFrame()

# ============================================================
# 7. SAVE MASTER RESULTS FILES
# ============================================================

inventory_path = (
    OUTPUTS_PATH /
    "master_results_inventory.csv"
)

inventory_df = master_inventory_df.copy()

inventory_df.to_csv(
    inventory_path,
    index=False
)

if not performance_df.empty:

    performance_path = (
        OUTPUTS_PATH /
        "master_model_performance.csv"
    )

    performance_df.to_csv(
        performance_path,
        index=False
    )

if not feature_importance_df.empty:

    feature_importance_path = (
        OUTPUTS_PATH /
        "master_feature_importance.csv"
    )

    feature_importance_df.to_csv(
        feature_importance_path,
        index=False
    )

if not robustness_df.empty:

    robustness_path = (
        OUTPUTS_PATH /
        "master_robustness_results.csv"
    )

    robustness_df.to_csv(
        robustness_path,
        index=False
    )

# ============================================================
# 8. COMPLETION
# ============================================================

print("\n" + "=" * 80)
print("STEP 8 COMPLETED")
print("=" * 80)

print("\nFiles Generated:")

print("1. master_results_inventory.csv")

if not performance_df.empty:
    print("2. master_model_performance.csv")

if not feature_importance_df.empty:
    print("3. master_feature_importance.csv")

if not robustness_df.empty:
    print("4. master_robustness_results.csv")

print("\nMaster results consolidation completed.")

print("=" * 80)

# ============================================================
# PHASE 16.1 — STEP 9
# RESEARCH FINDINGS SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.1 — STEP 9: RESEARCH FINDINGS SUMMARY")
print("=" * 80)

import pandas as pd
from pathlib import Path

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI"
)

OUTPUTS_PATH = PROJECT_ROOT / "outputs"

# ============================================================
# 2. LOAD MASTER RESULTS
# ============================================================

performance_file = (
    OUTPUTS_PATH / "master_model_performance.csv"
)

importance_file = (
    OUTPUTS_PATH / "master_feature_importance.csv"
)

if performance_file.exists():

    performance_df = pd.read_csv(performance_file)

else:

    raise FileNotFoundError(
        "Master model performance file not found."
    )

if importance_file.exists():

    importance_df = pd.read_csv(importance_file)

else:

    raise FileNotFoundError(
        "Master feature importance file not found."
    )

# ============================================================
# 3. IDENTIFY BEST MODELS
# ============================================================

print("\n" + "=" * 80)
print("MODEL PERFORMANCE FINDINGS")
print("=" * 80)

# Remove duplicate rows
performance_df = performance_df.drop_duplicates()

# Best model based on MAE
best_mae_model = performance_df.loc[
    performance_df["MAE"].idxmin()
]

# Best model based on RMSE
best_rmse_model = performance_df.loc[
    performance_df["RMSE"].idxmin()
]

# Best model based on R2
best_r2_model = performance_df.loc[
    performance_df["R2"].idxmax()
]

print("\nBest Model by MAE:")
print(best_mae_model.to_string())

print("\nBest Model by RMSE:")
print(best_rmse_model.to_string())

print("\nBest Model by R2:")
print(best_r2_model.to_string())

# ============================================================
# 4. IDENTIFY BEST DIRECTIONAL ACCURACY
# ============================================================

if "Directional_Accuracy" in performance_df.columns:

    directional_df = performance_df.dropna(
        subset=["Directional_Accuracy"]
    )

    if not directional_df.empty:

        best_directional_model = directional_df.loc[
            directional_df["Directional_Accuracy"].idxmax()
        ]

        print("\n" + "=" * 80)
        print("BEST MODEL BY DIRECTIONAL ACCURACY")
        print("=" * 80)

        print(best_directional_model.to_string())

# ============================================================
# 5. IDENTIFY TOP SHAP FEATURES
# ============================================================

importance_df = importance_df.dropna(
    subset=["SHAP_Importance"]
)

importance_df = importance_df.sort_values(
    "SHAP_Importance",
    ascending=False
)

top_10_shap = importance_df.head(10)

print("\n" + "=" * 80)
print("TOP 10 SHAP FEATURES")
print("=" * 80)

print(
    top_10_shap[
        ["Feature", "SHAP_Importance"]
    ].to_string(index=False)
)

# ============================================================
# 6. IDENTIFY TOP RANDOM FOREST FEATURES
# ============================================================

rf_importance_df = importance_df.dropna(
    subset=["RF_Importance"]
)

rf_importance_df = rf_importance_df.sort_values(
    "RF_Importance",
    ascending=False
)

top_10_rf = rf_importance_df.head(10)

print("\n" + "=" * 80)
print("TOP 10 RANDOM FOREST FEATURES")
print("=" * 80)

print(
    top_10_rf[
        ["Feature", "RF_Importance"]
    ].to_string(index=False)
)

# ============================================================
# 7. GENERATE FINDINGS TEXT
# ============================================================

findings = []

findings.append(
    "RESEARCH FINDINGS SUMMARY"
)

findings.append("=" * 80)

findings.append(
    "\nMODEL PERFORMANCE"
)

findings.append(
    f"Best MAE model: {best_mae_model['Model']} "
    f"(MAE = {best_mae_model['MAE']:.6f})"
)

findings.append(
    f"Best RMSE model: {best_rmse_model['Model']} "
    f"(RMSE = {best_rmse_model['RMSE']:.6f})"
)

findings.append(
    f"Best R2 model: {best_r2_model['Model']} "
    f"(R2 = {best_r2_model['R2']:.6f})"
)

if "Directional_Accuracy" in performance_df.columns:

    directional_df = performance_df.dropna(
        subset=["Directional_Accuracy"]
    )

    if not directional_df.empty:

        findings.append(
            f"Best directional accuracy model: "
            f"{best_directional_model['Model']} "
            f"({best_directional_model['Directional_Accuracy']:.2f}%)"
        )

findings.append(
    "\nTOP SHAP FEATURES"
)

for rank, (_, row) in enumerate(
    top_10_shap.iterrows(),
    start=1
):

    findings.append(
        f"{rank}. {row['Feature']} - "
        f"{row['SHAP_Importance']:.6f}"
    )

findings.append(
    "\nTOP RANDOM FOREST FEATURES"
)

for rank, (_, row) in enumerate(
    top_10_rf.iterrows(),
    start=1
):

    findings.append(
        f"{rank}. {row['Feature']} - "
        f"{row['RF_Importance']:.6f}"
    )

# ============================================================
# 8. SAVE FINDINGS SUMMARY
# ============================================================

summary_path = (
    OUTPUTS_PATH /
    "research_findings_summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("\n".join(findings))

# ============================================================
# 9. COMPLETION
# ============================================================

print("\n" + "=" * 80)
print("STEP 9 COMPLETED")
print("=" * 80)

print("\nResearch Findings Summary Saved:")
print(summary_path)

print("\n" + "=" * 80)

# ============================================================
# PHASE 16.1 — STEP 10
# FINAL RESEARCH FINDINGS REVIEW
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.1 — STEP 10: FINAL RESEARCH FINDINGS REVIEW")
print("=" * 80)

# ------------------------------------------------------------
# 1. LOAD RESEARCH FINDINGS SUMMARY
# ------------------------------------------------------------

summary_path = OUTPUTS_PATH / "research_findings_summary.txt"

if summary_path.exists():

    with open(summary_path, "r", encoding="utf-8") as file:
        findings_text = file.read()

    print("\nRESEARCH FINDINGS SUMMARY")
    print("=" * 80)
    print(findings_text)

else:
    print("Research findings summary file NOT FOUND.")

# ------------------------------------------------------------
# 2. CHECK IMPORTANT OUTPUT FILES
# ------------------------------------------------------------

required_files = [
    "master_model_performance.csv",
    "master_feature_importance.csv",
    "master_robustness_results.csv",
    "master_results_inventory.csv",
    "final_validation_audit_summary.csv",
    "final_validation_audit_report.txt",
    "research_findings_summary.txt"
]

print("\n" + "=" * 80)
print("FINAL OUTPUT FILE CHECK")
print("=" * 80)

for file_name in required_files:

    file_path = OUTPUTS_PATH / file_name

    if file_path.exists():
        print(f"[FOUND] {file_name}")
    else:
        print(f"[MISSING] {file_name}")

# ------------------------------------------------------------
# 3. FINAL PROJECT STATUS
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("PHASE 16.1 — STEP 10 COMPLETED")
print("=" * 80)

print("Research findings summary reviewed.")
print("Required project outputs checked.")
print("Final research consolidation review completed.")

print("=" * 80)