from pathlib import Path
import pandas as pd

# ============================================================
# PHASE 17.2 — MODEL PERFORMANCE FINDINGS
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

PERFORMANCE_FILE = OUTPUT_DIR / "master_model_performance.csv"

print("=" * 80)
print("PHASE 17.2 — MODEL PERFORMANCE FINDINGS")
print("=" * 80)


# ============================================================
# 1. LOAD PERFORMANCE DATA
# ============================================================

df = pd.read_csv(PERFORMANCE_FILE)

print("\n1. ORIGINAL PERFORMANCE DATA")
print("-" * 80)

print(df.to_string(index=False))


# ============================================================
# 2. CLEAN DUPLICATE R2 COLUMNS
# ============================================================

print("\n\n2. DATA STRUCTURE CLEANING")
print("-" * 80)

# Use R2_Score if available; otherwise use R2
if "R2_Score" in df.columns:
    df["R2_Final"] = df["R2_Score"]

elif "R2" in df.columns:
    df["R2_Final"] = df["R2"]

else:
    raise ValueError("No R2 column found.")

# Remove duplicate R2-related columns from analysis
print("R2 metric selected for analysis: R2_Final")


# ============================================================
# 3. REQUIRED COLUMN CHECK
# ============================================================

required_columns = [
    "Model",
    "MAE",
    "RMSE",
    "R2_Final"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Required column missing: {column}"
        )

print("Required performance columns verified.")


# ============================================================
# 4. BEST MODEL IDENTIFICATION
# ============================================================

print("\n\n3. BEST MODEL IDENTIFICATION")
print("-" * 80)

best_mae = df.loc[df["MAE"].idxmin()]

best_rmse = df.loc[df["RMSE"].idxmin()]

best_r2 = df.loc[df["R2_Final"].idxmax()]

print("\nBest MAE Model:")
print(f"Model: {best_mae['Model']}")
print(f"MAE  : {best_mae['MAE']:.6f}")

print("\nBest RMSE Model:")
print(f"Model: {best_rmse['Model']}")
print(f"RMSE : {best_rmse['RMSE']:.6f}")

print("\nBest R2 Model:")
print(f"Model: {best_r2['Model']}")
print(f"R2   : {best_r2['R2_Final']:.6f}")


# ============================================================
# 5. BASELINE IDENTIFICATION
# ============================================================

print("\n\n4. BASELINE COMPARISON")
print("-" * 80)

baseline_rows = df[
    df["Model"].astype(str).str.lower().str.contains("baseline")
]

if baseline_rows.empty:

    raise ValueError("Baseline model not found.")

baseline = baseline_rows.iloc[0]

print("\nBASELINE PERFORMANCE")

print(f"MAE  : {baseline['MAE']:.6f}")
print(f"RMSE : {baseline['RMSE']:.6f}")
print(f"R2   : {baseline['R2_Final']:.6f}")


# ============================================================
# 6. MACHINE LEARNING COMPARISON
# ============================================================

ml_models = df[
    ~df["Model"].astype(str).str.lower().str.contains("baseline")
]

print("\nMACHINE LEARNING MODEL COMPARISON")

for _, row in ml_models.iterrows():

    print("\n" + "-" * 60)

    print(f"Model: {row['Model']}")

    mae_difference = row["MAE"] - baseline["MAE"]

    rmse_difference = row["RMSE"] - baseline["RMSE"]

    r2_difference = row["R2_Final"] - baseline["R2_Final"]

    print(f"MAE Difference  : {mae_difference:.6f}")

    print(f"RMSE Difference : {rmse_difference:.6f}")

    print(f"R2 Difference   : {r2_difference:.6f}")

    if mae_difference < 0:

        print("MAE: Better than baseline")

    else:

        print("MAE: Worse than baseline")

    if rmse_difference < 0:

        print("RMSE: Better than baseline")

    else:

        print("RMSE: Worse than baseline")

    if r2_difference > 0:

        print("R2: Better than baseline")

    else:

        print("R2: Worse than baseline")


# ============================================================
# 7. R2 INTERPRETATION
# ============================================================

print("\n\n5. R-SQUARED INTERPRETATION")
print("-" * 80)

for _, row in df.iterrows():

    print(f"\nModel: {row['Model']}")

    r2_value = row["R2_Final"]

    if r2_value < 0:

        print(
            "The model has negative R2, indicating that its "
            "predictions perform worse than predicting the "
            "test-set mean under the R2 benchmark."
        )

    elif r2_value == 0:

        print(
            "The model has R2 approximately equal to zero, "
            "indicating no improvement over the mean benchmark "
            "in explaining test-set variation."
        )

    else:

        print(
            "The model has positive R2, indicating that it "
            "explains some variation in the test-set target "
            "relative to the mean benchmark."
        )


# ============================================================
# 8. OVERALL RESEARCH FINDING
# ============================================================

print("\n\n6. OVERALL RESEARCH FINDING")
print("-" * 80)

ml_best_mae = ml_models.loc[ml_models["MAE"].idxmin()]

ml_best_rmse = ml_models.loc[ml_models["RMSE"].idxmin()]

ml_best_r2 = ml_models.loc[ml_models["R2_Final"].idxmax()]

print(f"""
BEST MACHINE LEARNING MODEL BY MAE:
{ml_best_mae['Model']} — {ml_best_mae['MAE']:.6f}

BEST MACHINE LEARNING MODEL BY RMSE:
{ml_best_rmse['Model']} — {ml_best_rmse['RMSE']:.6f}

BEST MACHINE LEARNING MODEL BY R2:
{ml_best_r2['Model']} — {ml_best_r2['R2_Final']:.6f}

BASELINE MODEL:
{baseline['Model']}

The machine learning models must be evaluated against the
baseline before making conclusions about predictive improvement.

Predictive performance alone does not establish trading
profitability.
""")


# ============================================================
# 9. SAVE CLEANED FINDINGS
# ============================================================

findings = df[
    ["Model", "MAE", "RMSE", "R2_Final"]
].copy()

if "Directional_Accuracy" in df.columns:

    findings["Directional_Accuracy"] = df[
        "Directional_Accuracy"
    ]

OUTPUT_FILE = OUTPUT_DIR / "model_performance_findings_clean.csv"

findings.to_csv(OUTPUT_FILE, index=False)

print("\n\n7. OUTPUT FILE")
print("-" * 80)

print(f"Saved to:\n{OUTPUT_FILE}")


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 17.2 COMPLETED SUCCESSFULLY")
print("=" * 80)
