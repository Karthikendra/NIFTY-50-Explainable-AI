from pathlib import Path
import pandas as pd

# ============================================================
# PHASE 17.1 — FINAL RESEARCH FINDINGS CONSOLIDATION
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

print("=" * 80)
print("PHASE 17.1 — FINAL RESEARCH FINDINGS")
print("=" * 80)


# ============================================================
# 1. MODEL PERFORMANCE
# ============================================================

print("\n1. MODEL PERFORMANCE FINDINGS")
print("-" * 80)

performance_file = OUTPUT_DIR / "master_model_performance.csv"

if performance_file.exists():

    performance_df = pd.read_csv(performance_file)

    print("\nMODEL PERFORMANCE DATA:")
    print(performance_df.to_string(index=False))

else:
    print("Model performance file not found.")


# ============================================================
# 2. FEATURE IMPORTANCE
# ============================================================

print("\n\n2. FEATURE IMPORTANCE FINDINGS")
print("-" * 80)

importance_file = OUTPUT_DIR / "master_feature_importance.csv"

if importance_file.exists():

    importance_df = pd.read_csv(importance_file)

    print("\nTOP FEATURES:")
    print(importance_df.head(10).to_string(index=False))

else:
    print("Feature importance file not found.")


# ============================================================
# 3. ROBUSTNESS RESULTS
# ============================================================

print("\n\n3. ROBUSTNESS FINDINGS")
print("-" * 80)

robustness_file = OUTPUT_DIR / "master_robustness_results.csv"

if robustness_file.exists():

    robustness_df = pd.read_csv(robustness_file)

    print("\nROBUSTNESS RESULTS:")
    print(robustness_df.to_string(index=False))

else:
    print("Robustness file not found.")


# ============================================================
# 4. RESIDUAL ANALYSIS
# ============================================================

print("\n\n4. RESIDUAL ANALYSIS FINDINGS")
print("-" * 80)

residual_file = OUTPUT_DIR / "residual_analysis_summary.csv"

if residual_file.exists():

    residual_df = pd.read_csv(residual_file)

    print("\nRESIDUAL SUMMARY:")
    print(residual_df.to_string(index=False))

else:
    print("Residual analysis file not found.")


# ============================================================
# 5. INDEPENDENT MODEL VALIDATION
# ============================================================

print("\n\n5. INDEPENDENT VALIDATION FINDINGS")
print("-" * 80)

validation_file = OUTPUT_DIR / "independent_metrics_audit.csv"

if validation_file.exists():

    validation_df = pd.read_csv(validation_file)

    print("\nINDEPENDENT VALIDATION RESULTS:")
    print(validation_df.to_string(index=False))

else:
    print("Independent validation file not found.")


# ============================================================
# 6. PREDICTION INTEGRITY
# ============================================================

print("\n\n6. PREDICTION INTEGRITY FINDINGS")
print("-" * 80)

prediction_file = OUTPUT_DIR / "model_predictions_audit.csv"

if prediction_file.exists():

    prediction_df = pd.read_csv(prediction_file)

    print(f"\nTotal Prediction Records: {len(prediction_df)}")

    print("\nPrediction Dataset Columns:")
    print(list(prediction_df.columns))

else:
    print("Prediction audit file not found.")


# ============================================================
# 7. FINAL SUMMARY
# ============================================================

print("\n\n7. FINAL RESEARCH SUMMARY")
print("-" * 80)

print("""
The research findings will be interpreted using the consolidated
model performance, feature importance, residual analysis,
robustness results, and independent validation outputs.

All conclusions must be supported by the actual results.

The findings will distinguish predictive performance from
explainability and will avoid claims of trading profitability
unless supported by a separate realistic financial evaluation.
""")


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 17.1 COMPLETED")
print("=" * 80)