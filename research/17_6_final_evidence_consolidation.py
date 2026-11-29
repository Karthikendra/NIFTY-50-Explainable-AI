from pathlib import Path
import pandas as pd

# ============================================================
# PHASE 17.6 — FINAL RESEARCH EVIDENCE CONSOLIDATION
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

print("=" * 80)
print("PHASE 17.6 — FINAL RESEARCH EVIDENCE CONSOLIDATION")
print("=" * 80)


# ============================================================
# 1. DEFINE INPUT FILES
# ============================================================

INPUT_FILES = {

    "Model Performance":
        "model_performance_findings_clean.csv",

    "SHAP Findings":
        "shap_findings_clean.csv",

    "Random Forest Importance":
        "rf_importance_findings_clean.csv",

    "SHAP RF Comparison":
        "shap_rf_comparison_findings.csv",

    "Residual Analysis":
        "residual_analysis_findings_clean.csv",

    "Validation Inventory":
        "validation_evidence_inventory.csv",

    "Validation Status":
        "validation_status_summary.csv"
}


# ============================================================
# 2. LOAD FILES
# ============================================================

print("\n1. LOADING RESEARCH EVIDENCE")
print("-" * 80)

loaded_data = {}

for dataset_name, filename in INPUT_FILES.items():

    file_path = OUTPUT_DIR / filename

    if file_path.exists():

        try:

            df = pd.read_csv(file_path)

            loaded_data[dataset_name] = df

            print(f"\n[LOADED] {dataset_name}")

            print(f"File: {filename}")

            print(f"Shape: {df.shape}")

        except Exception as error:

            print(f"\n[ERROR] {filename}")

            print(error)

    else:

        print(f"\n[NOT AVAILABLE] {filename}")


# ============================================================
# 3. CREATE EVIDENCE INVENTORY
# ============================================================

print("\n\n2. EVIDENCE INVENTORY")
print("-" * 80)

inventory = []

for dataset_name, filename in INPUT_FILES.items():

    file_path = OUTPUT_DIR / filename

    if file_path.exists():

        if dataset_name in loaded_data:

            df = loaded_data[dataset_name]

            status = "Available"

            rows = len(df)

            columns = len(df.columns)

        else:

            status = "Read Error"

            rows = None

            columns = None

    else:

        status = "Missing"

        rows = None

        columns = None

    inventory.append({

        "Evidence_Category": dataset_name,

        "File_Name": filename,

        "Availability": status,

        "Rows": rows,

        "Columns": columns

    })


inventory_df = pd.DataFrame(inventory)

print(
    inventory_df.to_string(
        index=False
    )
)


# ============================================================
# 4. CONSOLIDATE MODEL PERFORMANCE
# ============================================================

print("\n\n3. MODEL PERFORMANCE EVIDENCE")
print("-" * 80)

performance_df = loaded_data.get(
    "Model Performance"
)

if performance_df is not None:

    print(
        performance_df.to_string(
            index=False
        )
    )

else:

    print(
        "Model performance findings unavailable."
    )


# ============================================================
# 5. CONSOLIDATE EXPLAINABILITY
# ============================================================

print("\n\n4. EXPLAINABILITY EVIDENCE")
print("-" * 80)

shap_df = loaded_data.get(
    "SHAP Findings"
)

rf_df = loaded_data.get(
    "Random Forest Importance"
)

comparison_df = loaded_data.get(
    "SHAP RF Comparison"
)


if shap_df is not None:

    print("\nTOP SHAP FEATURES:")

    print(
        shap_df.head(10).to_string(
            index=False
        )
    )


if rf_df is not None:

    print("\nTOP RANDOM FOREST FEATURES:")

    print(
        rf_df.head(10).to_string(
            index=False
        )
    )


if comparison_df is not None:

    print("\nSHAP VS RANDOM FOREST COMPARISON:")

    print(
        comparison_df.head(10).to_string(
            index=False
        )
    )


# ============================================================
# 6. CONSOLIDATE RESIDUAL ANALYSIS
# ============================================================

print("\n\n5. RESIDUAL ANALYSIS EVIDENCE")
print("-" * 80)

residual_df = loaded_data.get(
    "Residual Analysis"
)

if residual_df is not None:

    print(
        residual_df.to_string(
            index=False
        )
    )

else:

    print(
        "Residual findings unavailable."
    )


# ============================================================
# 7. CONSOLIDATE VALIDATION EVIDENCE
# ============================================================

print("\n\n6. VALIDATION EVIDENCE")
print("-" * 80)

validation_inventory = loaded_data.get(
    "Validation Inventory"
)

validation_status = loaded_data.get(
    "Validation Status"
)


if validation_inventory is not None:

    print("\nVALIDATION INVENTORY:")

    print(
        validation_inventory.to_string(
            index=False
        )
    )


if validation_status is not None:

    print("\nVALIDATION STATUS:")

    print(
        validation_status.to_string(
            index=False
        )
    )


# ============================================================
# 8. CREATE MASTER EVIDENCE SUMMARY
# ============================================================

print("\n\n7. MASTER EVIDENCE SUMMARY")
print("-" * 80)

master_summary = []

for dataset_name, df in loaded_data.items():

    master_summary.append({

        "Evidence_Category": dataset_name,

        "Available": True,

        "Rows": len(df),

        "Columns": len(df.columns),

        "Source_File": INPUT_FILES[dataset_name]

    })


master_summary_df = pd.DataFrame(
    master_summary
)

print(
    master_summary_df.to_string(
        index=False
    )
)


# ============================================================
# 9. SAVE CONSOLIDATED EVIDENCE
# ============================================================

print("\n\n8. SAVING CONSOLIDATED EVIDENCE")
print("-" * 80)

INVENTORY_FILE = (
    OUTPUT_DIR
    / "final_research_evidence_inventory.csv"
)

MASTER_SUMMARY_FILE = (
    OUTPUT_DIR
    / "final_research_evidence_summary.csv"
)


inventory_df.to_csv(
    INVENTORY_FILE,
    index=False
)

master_summary_df.to_csv(
    MASTER_SUMMARY_FILE,
    index=False
)


print(
    f"\nInventory saved:\n{INVENTORY_FILE}"
)

print(
    f"\nMaster summary saved:\n{MASTER_SUMMARY_FILE}"
)


# ============================================================
# 10. FINAL INTERPRETATION
# ============================================================

print("\n\n9. FINAL EVIDENCE INTERPRETATION")
print("-" * 80)

print("""
The research evidence has been consolidated from the
available model-performance, explainability, residual,
and validation outputs.

The consolidated inventory provides a record of the
evidence files available for final research interpretation.

The results should be interpreted using the actual
numerical outputs rather than the availability of files.

Predictive performance, explainability, residual behaviour,
validation evidence, and financial profitability are
separate concepts and should not be treated as equivalent.
""")


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 17.6 COMPLETED")
print("=" * 80)