from pathlib import Path
import pandas as pd

# ============================================================
# PHASE 17.7 — FINAL RESEARCH READINESS AUDIT
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI"
)

DATA_DIR = PROJECT_ROOT / "data"

RAW_DIR = DATA_DIR / "raw"

PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = PROJECT_ROOT / "outputs"

RESEARCH_DIR = PROJECT_ROOT / "research"

print("=" * 80)
print("PHASE 17.7 — FINAL RESEARCH READINESS AUDIT")
print("=" * 80)


# ============================================================
# 1. DEFINE REQUIRED PROJECT COMPONENTS
# ============================================================

REQUIRED_COMPONENTS = {

    # DATA
    "Raw Dataset":
        RAW_DIR / "nifty50_historical_data.csv",

    "Processed Dataset":
        PROCESSED_DIR / "nifty50_feature_engineered.csv",

    # PERFORMANCE
    "Model Performance":
        OUTPUT_DIR / "master_model_performance.csv",

    "Clean Performance Findings":
        OUTPUT_DIR / "model_performance_findings_clean.csv",

    # EXPLAINABILITY
    "Master Feature Importance":
        OUTPUT_DIR / "master_feature_importance.csv",

    "SHAP Findings":
        OUTPUT_DIR / "shap_findings_clean.csv",

    "Random Forest Findings":
        OUTPUT_DIR / "rf_importance_findings_clean.csv",

    "SHAP RF Comparison":
        OUTPUT_DIR / "shap_rf_comparison_findings.csv",

    # RESIDUALS
    "Residual Summary":
        OUTPUT_DIR / "residual_analysis_summary.csv",

    "Residual Findings":
        OUTPUT_DIR / "residual_analysis_findings_clean.csv",

    # VALIDATION
    "Independent Metrics Audit":
        OUTPUT_DIR / "independent_metrics_audit.csv",

    "Performance Consistency Audit":
        OUTPUT_DIR / "performance_consistency_audit.csv",

    "Benchmark Comparison Audit":
        OUTPUT_DIR / "benchmark_comparison_audit.csv",

    "Prediction Integrity Audit":
        OUTPUT_DIR / "model_predictions_audit.csv",

    "Residual Audit":
        OUTPUT_DIR / "model_residuals_audit.csv",

    "Robustness Results":
        OUTPUT_DIR / "master_robustness_results.csv",

    "Validation Evidence Inventory":
        OUTPUT_DIR / "validation_evidence_inventory.csv",

    # FINAL RESEARCH EVIDENCE
    "Research Evidence Inventory":
        OUTPUT_DIR / "final_research_evidence_inventory.csv",

    "Research Evidence Summary":
        OUTPUT_DIR / "final_research_evidence_summary.csv",

    # RESEARCH SCRIPTS
    "Final Research Findings Script":
        RESEARCH_DIR / "17_1_final_research_findings.py",

    "Model Performance Findings Script":
        RESEARCH_DIR / "17_2_model_performance_findings.py",

    "Explainability Findings Script":
        RESEARCH_DIR / "17_3_explainability_findings.py",

    "Residual Findings Script":
        RESEARCH_DIR / "17_4_residual_analysis_findings.py",

    "Validation Findings Script":
        RESEARCH_DIR / "17_5_robustness_validation_findings.py",

    "Evidence Consolidation Script":
        RESEARCH_DIR / "17_6_final_evidence_consolidation.py"
}


# ============================================================
# 2. AUDIT FILE AVAILABILITY
# ============================================================

print("\n1. COMPONENT AVAILABILITY AUDIT")
print("-" * 80)

audit_results = []

for component_name, file_path in REQUIRED_COMPONENTS.items():

    exists = file_path.exists()

    if exists:

        status = "AVAILABLE"

    else:

        status = "MISSING"

    audit_results.append({

        "Component": component_name,

        "Path": str(file_path),

        "Status": status,

        "Exists": exists

    })

    print(
        f"{status:10} | {component_name}"
    )


audit_df = pd.DataFrame(
    audit_results
)


# ============================================================
# 3. CALCULATE READINESS
# ============================================================

print("\n\n2. READINESS SUMMARY")
print("-" * 80)

total_components = len(audit_df)

available_components = audit_df[
    "Exists"
].sum()

missing_components = (
    total_components
    - available_components
)

readiness_percentage = (
    available_components
    / total_components
    * 100
)


print(
    f"Total Components: "
    f"{total_components}"
)

print(
    f"Available Components: "
    f"{available_components}"
)

print(
    f"Missing Components: "
    f"{missing_components}"
)

print(
    f"Readiness Percentage: "
    f"{readiness_percentage:.2f}%"
)


# ============================================================
# 4. LIST MISSING COMPONENTS
# ============================================================

print("\n\n3. MISSING COMPONENTS")
print("-" * 80)

missing_df = audit_df[
    audit_df["Exists"] == False
]

if missing_df.empty:

    print(
        "All required components are available."
    )

else:

    print(
        missing_df[
            [
                "Component",
                "Path"
            ]
        ].to_string(
            index=False
        )
    )


# ============================================================
# 5. PROJECT READINESS CLASSIFICATION
# ============================================================

print("\n\n4. PROJECT READINESS CLASSIFICATION")
print("-" * 80)

if readiness_percentage == 100:

    readiness_status = (
        "ALL REQUIRED COMPONENTS AVAILABLE"
    )

elif readiness_percentage >= 90:

    readiness_status = (
        "NEARLY READY — REVIEW MISSING COMPONENTS"
    )

elif readiness_percentage >= 75:

    readiness_status = (
        "PARTIALLY READY — ADDITIONAL WORK REQUIRED"
    )

else:

    readiness_status = (
        "NOT READY — IMPORTANT COMPONENTS MISSING"
    )


print(
    readiness_status
)


# ============================================================
# 6. RESEARCH PHASE STATUS
# ============================================================

print("\n\n5. RESEARCH PHASE STATUS")
print("-" * 80)

PHASE_STATUS = {

    "Data Collection":
        "Completed — requires freshness review",

    "EDA":
        "Completed",

    "Feature Engineering":
        "Completed",

    "ML Preparation":
        "Completed",

    "Model Training":
        "Completed",

    "Model Evaluation":
        "Completed",

    "Explainable AI":
        "Completed",

    "Validation":
        "Completed — audit outcomes require final interpretation",

    "Research Interpretation":
        "Completed — consolidated evidence review pending",

    "Final Research Report":
        "Pending",

    "Final Presentation":
        "Pending",

    "Daily Prediction Application":
        "Future Development"

}


for phase, status in PHASE_STATUS.items():

    print(
        f"{phase:30} | {status}"
    )


# ============================================================
# 7. SAVE READINESS AUDIT
# ============================================================

print("\n\n6. SAVING READINESS AUDIT")
print("-" * 80)

AUDIT_OUTPUT = (
    OUTPUT_DIR
    / "research_readiness_audit.csv"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "research_readiness_summary.csv"
)


audit_df.to_csv(
    AUDIT_OUTPUT,
    index=False
)


summary_df = pd.DataFrame([{

    "Total_Components":
        total_components,

    "Available_Components":
        available_components,

    "Missing_Components":
        missing_components,

    "Readiness_Percentage":
        readiness_percentage,

    "Readiness_Status":
        readiness_status

}])


summary_df.to_csv(
    SUMMARY_OUTPUT,
    index=False
)


print(
    f"Audit saved:\n{AUDIT_OUTPUT}"
)

print(
    f"\nSummary saved:\n{SUMMARY_OUTPUT}"
)


# ============================================================
# 8. FINAL CONCLUSION
# ============================================================

print("\n\n7. FINAL RESEARCH READINESS CONCLUSION")
print("-" * 80)

print(f"""
Research readiness assessment:

Total components checked: {total_components}

Available components: {available_components}

Missing components: {missing_components}

Readiness: {readiness_percentage:.2f}%

Status: {readiness_status}

This audit evaluates project file completeness.
It does not independently verify scientific validity,
model performance, or investment profitability.

The final research report must be based on the verified
results, documented limitations, and actual findings.
""")


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 17.7 COMPLETED")
print("=" * 80)