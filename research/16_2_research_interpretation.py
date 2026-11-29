# ============================================================
# PHASE 16.2 — STEP 1
# RESEARCH FINDINGS INTERPRETATION
# ============================================================

from pathlib import Path
import pandas as pd

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI"
)

OUTPUTS_PATH = PROJECT_ROOT / "outputs"

# ============================================================
# 2. LOAD RESEARCH FINDINGS SUMMARY
# ============================================================

summary_file = OUTPUTS_PATH / "research_findings_summary.txt"

print("=" * 80)
print("PHASE 16.2 — STEP 1: RESEARCH FINDINGS INSPECTION")
print("=" * 80)

if summary_file.exists():

    with open(summary_file, "r", encoding="utf-8") as file:
        research_summary = file.read()

    print("\nRESEARCH FINDINGS SUMMARY")
    print("=" * 80)

    print(research_summary)

else:

    print("ERROR: Research findings summary file not found.")

print("\n" + "=" * 80)
print("STEP 1 COMPLETED")
print("=" * 80)

# ============================================================
# PHASE 16.2 — STEP 2
# MODEL PERFORMANCE INTERPRETATION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.2 — STEP 2: MODEL PERFORMANCE INTERPRETATION")
print("=" * 80)

performance_file = OUTPUTS_PATH / "master_model_performance.csv"

if performance_file.exists():

    performance_df = pd.read_csv(performance_file)

    print("\nMODEL PERFORMANCE DATA")
    print("=" * 80)

    print(performance_df.to_string(index=False))

    # Identify best models
    best_mae = performance_df.loc[performance_df["MAE"].idxmin()]
    best_rmse = performance_df.loc[performance_df["RMSE"].idxmin()]
    best_r2 = performance_df.loc[performance_df["R2_Score"].idxmax()]

    print("\nBEST MODEL BY METRIC")
    print("=" * 80)

    print(f"Best MAE  : {best_mae['Model']} ({best_mae['MAE']:.6f})")
    print(f"Best RMSE : {best_rmse['Model']} ({best_rmse['RMSE']:.6f})")
    print(f"Best R²   : {best_r2['Model']} ({best_r2['R2_Score']:.6f})")

    print("\nINTERPRETATION")
    print("=" * 80)

    if best_mae["Model"] == "Baseline":
        print(
            "The baseline model achieved the lowest Mean Absolute Error."
        )

    if best_rmse["Model"] == "Baseline":
        print(
            "The baseline model achieved the lowest Root Mean Squared Error."
        )

    if best_r2["Model"] == "Baseline":
        print(
            "The baseline model achieved the highest R² score."
        )

    print(
        "\nThe machine learning models did not demonstrate superior "
        "out-of-sample return prediction performance compared with "
        "the baseline model."
    )

    print(
        "\nThe Random Forest model's directional accuracy should be "
        "evaluated separately and should not, by itself, be interpreted "
        "as evidence of trading profitability."
    )

else:

    print("Performance file not found.")

print("\n" + "=" * 80)
print("STEP 2 COMPLETED")
print("=" * 80)

# ============================================================
# PHASE 16.2 — STEP 3
# SHAP FEATURE INTERPRETATION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.2 — STEP 3: SHAP FEATURE INTERPRETATION")
print("=" * 80)

shap_file = OUTPUTS_PATH / "master_feature_importance.csv"

if shap_file.exists():

    shap_df = pd.read_csv(shap_file)

    print("\nCONSOLIDATED FEATURE IMPORTANCE")
    print("=" * 80)

    print(shap_df.head(15).to_string(index=False))

    # Identify SHAP column
    shap_column = "SHAP_Importance"

    if shap_column not in shap_df.columns:

        possible_columns = [
            col for col in shap_df.columns
            if "SHAP" in col.upper()
        ]

        if possible_columns:
            shap_column = possible_columns[0]

    if shap_column in shap_df.columns:

        shap_df = shap_df.sort_values(
            shap_column,
            ascending=False
        )

        print("\nTOP 10 SHAP FEATURES")
        print("=" * 80)

        top_10 = shap_df.head(10)

        for rank, (_, row) in enumerate(
            top_10.iterrows(), start=1
        ):

            print(
                f"{rank}. {row['Feature']} - "
                f"{row[shap_column]:.6f}"
            )

        print("\nSCIENTIFIC INTERPRETATION")
        print("=" * 80)

        print(
            "SHAP values quantify the contribution of features "
            "to model predictions within the fitted model."
        )

        print(
            "Higher mean absolute SHAP values indicate greater "
            "average influence on model predictions."
        )

        print(
            "These values do not establish causal relationships "
            "between features and future market returns."
        )

        print(
            "Feature importance should be interpreted cautiously "
            "because model predictive performance was weak "
            "relative to the baseline."
        )

    else:

        print("SHAP importance column could not be identified.")

else:

    print("SHAP feature importance file not found.")

print("\n" + "=" * 80)
print("STEP 3 COMPLETED")
print("=" * 80)

# ============================================================
# PHASE 16.2 — STEP 4
# RANDOM FOREST VS SHAP COMPARISON
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.2 — STEP 4: RF VS SHAP COMPARISON")
print("=" * 80)

feature_file = OUTPUTS_PATH / "master_feature_importance.csv"

if feature_file.exists():

    importance_df = pd.read_csv(feature_file)

    print("\nFEATURE IMPORTANCE COMPARISON")
    print("=" * 80)

    print(importance_df.to_string(index=False))

    # Rank features separately
    importance_df["RF_Rank"] = (
        importance_df["RF_Importance"]
        .rank(ascending=False, method="min")
    )

    importance_df["SHAP_Rank"] = (
        importance_df["SHAP_Importance"]
        .rank(ascending=False, method="min")
    )

    importance_df["Rank_Difference"] = (
        importance_df["RF_Rank"]
        - importance_df["SHAP_Rank"]
    )

    importance_df = importance_df.sort_values(
        "SHAP_Rank"
    )

    print("\nRANK COMPARISON")
    print("=" * 80)

    print(
        importance_df[
            [
                "Feature",
                "RF_Importance",
                "SHAP_Importance",
                "RF_Rank",
                "SHAP_Rank",
                "Rank_Difference"
            ]
        ].head(15).to_string(index=False)
    )

    print("\nINTERPRETATION")
    print("=" * 80)

    print(
        "Random Forest feature importance and SHAP importance "
        "measure feature relevance using different approaches."
    )

    print(
        "Differences in rankings indicate that a feature's "
        "importance under the Random Forest's internal importance "
        "measure may differ from its contribution to individual "
        "model predictions."
    )

    print(
        "The comparison is descriptive and does not establish "
        "causal importance or predictive reliability."
    )

else:

    print("Feature importance file not found.")

print("\n" + "=" * 80)
print("STEP 4 COMPLETED")
print("=" * 80)

# ============================================================
# PHASE 16.2 — STEP 5
# RESIDUAL ANALYSIS INTERPRETATION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.2 — STEP 5: RESIDUAL ANALYSIS INTERPRETATION")
print("=" * 80)

residual_file = OUTPUTS_PATH / "residual_analysis_summary.csv"

if residual_file.exists():

    residual_summary = pd.read_csv(residual_file)

    print("\nRESIDUAL ANALYSIS DATA")
    print("=" * 80)

    print(residual_summary.to_string(index=False))

    print("\nSCIENTIFIC INTERPRETATION")
    print("=" * 80)

    for _, row in residual_summary.iterrows():

        model = row["Model"]
        mean_residual = row["Mean_Residual"]
        median_residual = row["Median_Residual"]
        residual_std = row["Residual_Std"]

        print(f"\nMODEL: {model}")

        if mean_residual > 0:
            print(
                "The model tends to underpredict actual returns "
                "on average."
            )

        elif mean_residual < 0:
            print(
                "The model tends to overpredict actual returns "
                "on average."
            )

        else:
            print(
                "The model has approximately zero average residual."
            )

        print(f"Mean Residual: {mean_residual:.6f}")
        print(f"Median Residual: {median_residual:.6f}")
        print(f"Residual Standard Deviation: {residual_std:.6f}")

        print(
            "Residual analysis describes prediction errors "
            "and does not establish model profitability."
        )

else:

    print("Residual analysis summary file not found.")

print("\n" + "=" * 80)
print("STEP 5 COMPLETED")
print("=" * 80)

# ============================================================
# PHASE 16.2 — STEP 6
# ROBUSTNESS ANALYSIS INTERPRETATION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.2 — STEP 6: ROBUSTNESS ANALYSIS INTERPRETATION")
print("=" * 80)

robustness_file = OUTPUTS_PATH / "master_robustness_results.csv"

if robustness_file.exists():

    robustness_df = pd.read_csv(robustness_file)

    print("\nROBUSTNESS DATA")
    print("=" * 80)

    print(f"Total robustness records: {len(robustness_df)}")
    print("\nAvailable columns:")
    print(robustness_df.columns.tolist())

    print("\nROBUSTNESS RESULTS PREVIEW")
    print("=" * 80)

    print(robustness_df.head(20).to_string(index=False))

    print("\nSCIENTIFIC INTERPRETATION")
    print("=" * 80)

    print(
        "Robustness analysis evaluates whether model performance "
        "changes across different analytical conditions."
    )

    print(
        "Performance differences across market conditions may "
        "indicate that model behavior is not stable."
    )

    print(
        "Results involving extreme-return observations should be "
        "interpreted carefully because removing extreme values "
        "changes the evaluation sample."
    )

    print(
        "Robustness analysis does not establish future predictive "
        "performance or trading profitability."
    )

else:

    print("Robustness results file not found.")

print("\n" + "=" * 80)
print("STEP 6 COMPLETED")
print("=" * 80)

# ============================================================
# PHASE 16.2 — STEP 7
# ROBUSTNESS CATEGORY INSPECTION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.2 — STEP 7: ROBUSTNESS CATEGORY INSPECTION")
print("=" * 80)

robustness_file = OUTPUTS_PATH / "master_robustness_results.csv"

if robustness_file.exists():

    robustness_df = pd.read_csv(robustness_file)

    if "Robustness_Category" in robustness_df.columns:

        categories = robustness_df["Robustness_Category"].dropna().unique()

        print("\nROBUSTNESS CATEGORIES")
        print("=" * 80)

        for category in categories:

            category_df = robustness_df[
                robustness_df["Robustness_Category"] == category
            ]

            print("\n" + "=" * 80)
            print(f"CATEGORY: {category}")
            print("=" * 80)

            print(f"Records: {len(category_df)}")

            print(category_df.to_string(index=False))

    else:

        print("Robustness_Category column not found.")
        print("Available columns:")
        print(robustness_df.columns.tolist())

else:

    print("Robustness results file not found.")

print("\n" + "=" * 80)
print("STEP 7 COMPLETED")
print("=" * 80)

# ============================================================
# PHASE 16.2 — STEP 8
# CLEAN ROBUSTNESS RESULTS EXTRACTION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.2 — STEP 8: CLEAN ROBUSTNESS EXTRACTION")
print("=" * 80)

robustness_file = OUTPUTS_PATH / "master_robustness_results.csv"

if robustness_file.exists():

    robustness_df = pd.read_csv(robustness_file)

    categories = robustness_df["Robustness_Category"].dropna().unique()

    for category in categories:

        category_df = robustness_df[
            robustness_df["Robustness_Category"] == category
        ].copy()

        print("\n" + "=" * 80)
        print(f"CATEGORY: {category}")
        print("=" * 80)

        # Remove columns that are entirely empty within this category
        category_df = category_df.dropna(axis=1, how="all")

        print(category_df.to_string(index=False))

else:

    print("Robustness file not found.")

print("\n" + "=" * 80)
print("STEP 8 COMPLETED")
print("=" * 80)

# ============================================================
# PHASE 16.2 — STEP 9: OVERALL RESEARCH INTERPRETATION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.2 — STEP 9: OVERALL RESEARCH INTERPRETATION")
print("=" * 80)

print("\n1. MODEL PERFORMANCE")
print("=" * 80)

print(
    "The baseline model outperformed the machine learning models "
    "in MAE, RMSE, and R² on the test dataset."
)

print(
    "The machine learning models did not demonstrate superior "
    "out-of-sample return prediction performance."
)

print(
    "Random Forest achieved the highest directional accuracy "
    "among the machine learning models."
)

print(
    "However, directional accuracy alone does not establish "
    "trading profitability."
)

print("\n2. EXPLAINABLE AI FINDINGS")
print("=" * 80)

print(
    "SHAP analysis identified Daily_Return, MACD_Histogram, "
    "Drawdown, Lag_1, and Lag_10 among the most influential "
    "features for the Random Forest model."
)

print(
    "SHAP values explain the model's predictions and should not "
    "be interpreted as causal relationships."
)

print(
    "Feature importance reflects model behavior rather than "
    "independent financial significance."
)

print("\n3. ROBUSTNESS")
print("=" * 80)

print(
    "Robustness analysis examined model performance under "
    "different analytical conditions."
)

print(
    "Performance changes across conditions indicate that "
    "model results should be interpreted cautiously."
)

print(
    "Removing extreme-return observations changes the evaluation "
    "sample and should not replace the original test results."
)

print("\n4. OVERALL RESEARCH CONCLUSION")
print("=" * 80)

print(
    "The findings do not provide sufficient evidence that the "
    "evaluated machine learning models consistently predict "
    "next-day NIFTY 50 returns better than the baseline model."
)

print(
    "The study demonstrates the application of machine learning "
    "and Explainable AI techniques to financial time-series data."
)

print(
    "The results highlight the challenges of forecasting "
    "short-term market returns and the importance of rigorous "
    "out-of-sample evaluation."
)

print(
    "The findings should not be interpreted as evidence of "
    "investment profitability or as financial advice."
)

print("\n" + "=" * 80)
print("STEP 9 COMPLETED")
print("=" * 80)

# ============================================================
# PHASE 16.2 — STEP 10: RESEARCH LIMITATIONS & FUTURE SCOPE
# ============================================================

print("\n" + "=" * 80)
print("PHASE 16.2 — STEP 10: RESEARCH LIMITATIONS & FUTURE SCOPE")
print("=" * 80)

# ============================================================
# 1. RESEARCH LIMITATIONS
# ============================================================

print("\n1. RESEARCH LIMITATIONS")
print("=" * 80)

limitations = [
    "The study focuses on the NIFTY 50 index rather than "
    "individual constituent stocks.",

    "Short-term financial market returns are inherently "
    "difficult to predict.",

    "The study evaluates a limited selection of machine "
    "learning models.",

    "The model evaluation is based on a specific historical "
    "training and testing period.",

    "Model predictive performance does not directly establish "
    "trading profitability.",

    "Transaction costs, slippage, taxes, and execution "
    "constraints may affect practical trading outcomes.",

    "SHAP explains model predictions but does not establish "
    "causal relationships between features and returns.",

    "The findings may not generalize to other markets, "
    "assets, or future market conditions."
]

for i, limitation in enumerate(limitations, start=1):
    print(f"{i}. {limitation}")

# ============================================================
# 2. FUTURE RESEARCH DIRECTIONS
# ============================================================

print("\n2. FUTURE RESEARCH DIRECTIONS")
print("=" * 80)

future_scope = [
    "Extend the analysis to individual NIFTY 50 constituent stocks.",

    "Evaluate additional machine learning and deep learning "
    "models.",

    "Explore alternative prediction horizons such as weekly "
    "and monthly returns.",

    "Incorporate macroeconomic, fundamental, and sentiment "
    "variables where reliable data is available.",

    "Conduct realistic backtesting incorporating transaction "
    "costs and execution assumptions.",

    "Evaluate model performance across different market "
    "regimes and time periods.",

    "Investigate feature selection, hyperparameter tuning, "
    "and model stability.",

    "Explore alternative Explainable AI techniques and compare "
    "their explanations."
]

for i, direction in enumerate(future_scope, start=1):
    print(f"{i}. {direction}")

# ============================================================
# 3. FINAL SCIENTIFIC STATEMENT
# ============================================================

print("\n3. FINAL SCIENTIFIC STATEMENT")
print("=" * 80)

print(
    "This research provides an empirical evaluation of machine "
    "learning models and Explainable AI techniques for "
    "next-day NIFTY 50 return prediction."
)

print(
    "The results demonstrate the importance of baseline "
    "comparison, chronological testing, model validation, "
    "robustness assessment, and cautious interpretation "
    "of predictive results."
)

print(
    "Future research may improve the scope and applicability "
    "of the analysis through additional datasets, models, "
    "prediction horizons, and realistic financial evaluation."
)

print("\n" + "=" * 80)
print("STEP 10 COMPLETED")
print("=" * 80)