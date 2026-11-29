from pathlib import Path
import pandas as pd

# ============================================================
# PHASE 17.5 — ROBUSTNESS & VALIDATION FINDINGS
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

print("=" * 80)
print("PHASE 17.5 — ROBUSTNESS & VALIDATION FINDINGS")
print("=" * 80)


# ============================================================
# 1. DEFINE AUDIT FILES
# ============================================================

AUDIT_FILES = {

    "Master Robustness Results":
        "master_robustness_results.csv",

    "Independent Metrics Audit":
        "independent_metrics_audit.csv",

    "Performance Consistency Audit":
        "performance_consistency_audit.csv",

    "Benchmark Comparison Audit":
        "benchmark_comparison_audit.csv",

    "Prediction Integrity Audit":
        "model_predictions_audit.csv",

    "Residual Analysis Audit":
        "model_residuals_audit.csv",

    "Residual Summary":
        "residual_analysis_summary.csv",

    "Temporal Integrity Audit":
        "temporal_integrity_audit.csv",

    "Contamination Audit":
        "contamination_audit.csv",

    "Timing Audit":
        "timing_audit.csv"
}


# ============================================================
# 2. LOAD AVAILABLE FILES
# ============================================================

print("\n1. LOADING AUDIT FILES")
print("-" * 80)

loaded_files = {}

for audit_name, filename in AUDIT_FILES.items():

    file_path = OUTPUT_DIR / filename

    if file_path.exists():

        try:

            df = pd.read_csv(
                file_path
            )

            loaded_files[audit_name] = df

            print(
                f"\n[LOADED] {audit_name}"
            )

            print(
                f"File: {filename}"
            )

            print(
                f"Rows: {len(df)}"
            )

            print(
                f"Columns: {list(df.columns)}"
            )

        except Exception as error:

            print(
                f"\n[ERROR] Could not read {filename}"
            )

            print(
                error
            )

    else:

        print(
            f"\n[NOT FOUND] {filename}"
        )


# ============================================================
# 3. AUDIT FILE INVENTORY
# ============================================================

print("\n\n2. AUDIT FILE INVENTORY")
print("-" * 80)

inventory_results = []

for audit_name, filename in AUDIT_FILES.items():

    file_path = OUTPUT_DIR / filename

    if file_path.exists():

        if audit_name in loaded_files:

            df = loaded_files[audit_name]

            inventory_results.append({

                "Audit_Name": audit_name,

                "File_Name": filename,

                "File_Exists": True,

                "Rows": len(df),

                "Columns": len(df.columns),

                "Status": "Loaded Successfully"

            })

        else:

            inventory_results.append({

                "Audit_Name": audit_name,

                "File_Name": filename,

                "File_Exists": True,

                "Rows": None,

                "Columns": None,

                "Status": "Read Error"

            })

    else:

        inventory_results.append({

            "Audit_Name": audit_name,

            "File_Name": filename,

            "File_Exists": False,

            "Rows": None,

            "Columns": None,

            "Status": "File Not Found"

        })


inventory_df = pd.DataFrame(
    inventory_results
)

print(
    inventory_df.to_string(
        index=False
    )
)


# ============================================================
# 4. INSPECT ROBUSTNESS RESULTS
# ============================================================

print("\n\n3. ROBUSTNESS RESULTS")
print("-" * 80)

robustness_name = "Master Robustness Results"

if robustness_name in loaded_files:

    robustness_df = loaded_files[
        robustness_name
    ]

    print(
        "\nFull Robustness Dataset:"
    )

    print(
        robustness_df.to_string(
            index=False
        )
    )

    print(
        "\nRobustness Dataset Information:"
    )

    print(
        robustness_df.info()
    )

else:

    print(
        "Master robustness results were unavailable."
    )


# ============================================================
# 5. INSPECT INDEPENDENT METRICS
# ============================================================

print("\n\n4. INDEPENDENT METRIC VALIDATION")
print("-" * 80)

audit_name = "Independent Metrics Audit"

if audit_name in loaded_files:

    df = loaded_files[audit_name]

    print(
        "\nIndependent metrics audit:"
    )

    print(
        df.to_string(
            index=False
        )
    )

else:

    print(
        "Independent metrics audit unavailable."
    )


# ============================================================
# 6. INSPECT PERFORMANCE CONSISTENCY
# ============================================================

print("\n\n5. PERFORMANCE CONSISTENCY")
print("-" * 80)

audit_name = "Performance Consistency Audit"

if audit_name in loaded_files:

    df = loaded_files[audit_name]

    print(
        "\nPerformance consistency results:"
    )

    print(
        df.to_string(
            index=False
        )
    )

else:

    print(
        "Performance consistency audit unavailable."
    )


# ============================================================
# 7. INSPECT BENCHMARK COMPARISON
# ============================================================

print("\n\n6. BENCHMARK COMPARISON")
print("-" * 80)

audit_name = "Benchmark Comparison Audit"

if audit_name in loaded_files:

    df = loaded_files[audit_name]

    print(
        "\nBenchmark comparison:"
    )

    print(
        df.to_string(
            index=False
        )
    )

else:

    print(
        "Benchmark comparison audit unavailable."
    )


# ============================================================
# 8. AUTOMATIC STATUS IDENTIFICATION
# ============================================================

print("\n\n7. AUDIT STATUS ANALYSIS")
print("-" * 80)

status_results = []

for audit_name, df in loaded_files.items():

    status_columns = [

        column for column in df.columns

        if any(
            keyword in column.lower()

            for keyword in [
                "status",
                "result",
                "passed",
                "pass",
                "valid",
                "check"
            ]
        )
    ]

    print(
        f"\nAudit: {audit_name}"
    )

    print(
        f"Potential status columns: {status_columns}"
    )

    for column in status_columns:

        print(
            f"\nColumn: {column}"
        )

        print(
            df[column].value_counts(
                dropna=False
            ).to_string()
        )

        status_results.append({

            "Audit_Name": audit_name,

            "Status_Column": column,

            "Status_Values": str(
                df[column].value_counts(
                    dropna=False
                ).to_dict()
            )

        })


# ============================================================
# 9. VALIDATION EVIDENCE SUMMARY
# ============================================================

print("\n\n8. VALIDATION EVIDENCE SUMMARY")
print("-" * 80)

print("""
The validation evidence should be interpreted according to
the specific tests performed.

Independent metric validation evaluates whether reported
performance metrics can be reproduced.

Prediction integrity audits evaluate whether prediction
outputs are consistent with the intended evaluation data.

Temporal integrity audits assess chronological ordering
and the separation of training and testing observations.

Contamination audits investigate potential information
overlap or leakage-related concerns.

Benchmark comparison evaluates model performance against
a reference model.

Robustness analysis evaluates whether conclusions remain
consistent under the tests and alternative conditions
actually conducted.

The existence of an audit file does not automatically
mean that every test passed. Individual results must
be inspected before making a validation conclusion.
""")


# ============================================================
# 10. SAVE AUDIT INVENTORY
# ============================================================

print("\n\n9. SAVING VALIDATION INVENTORY")
print("-" * 80)

INVENTORY_OUTPUT = (
    OUTPUT_DIR
    / "validation_evidence_inventory.csv"
)

inventory_df.to_csv(
    INVENTORY_OUTPUT,
    index=False
)

print(
    f"Inventory saved:\n{INVENTORY_OUTPUT}"
)


# ============================================================
# 11. SAVE STATUS SUMMARY
# ============================================================

if status_results:

    status_df = pd.DataFrame(
        status_results
    )

    STATUS_OUTPUT = (
        OUTPUT_DIR
        / "validation_status_summary.csv"
    )

    status_df.to_csv(
        STATUS_OUTPUT,
        index=False
    )

    print(
        f"\nStatus summary saved:\n{STATUS_OUTPUT}"
    )

else:

    print(
        "\nNo automatically identifiable status "
        "columns were found."
    )


# ============================================================
# 12. FINAL FINDING
# ============================================================

print("\n\n10. FINAL VALIDATION FINDING")
print("-" * 80)

print("""
The research includes multiple validation and audit
components intended to evaluate data integrity,
chronological integrity, prediction integrity,
metric reproducibility, benchmark comparison,
and robustness.

The final reliability conclusion must be based on
the actual outcomes of these audits.

Successful validation of implementation and data
integrity does not imply strong predictive performance.

Likewise, robust model evaluation does not establish
investment profitability.
""")


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 17.5 COMPLETED")
print("=" * 80)