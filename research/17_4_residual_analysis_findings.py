from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# PHASE 17.4 — RESIDUAL ANALYSIS FINDINGS
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

RESIDUAL_SUMMARY_FILE = (
    OUTPUT_DIR / "residual_analysis_summary.csv"
)

PREDICTION_FILE = (
    OUTPUT_DIR / "model_predictions_audit.csv"
)

RESIDUAL_AUDIT_FILE = (
    OUTPUT_DIR / "model_residuals_audit.csv"
)

print("=" * 80)
print("PHASE 17.4 — RESIDUAL ANALYSIS FINDINGS")
print("=" * 80)


# ============================================================
# 1. LOAD EXISTING RESIDUAL SUMMARY
# ============================================================

print("\n1. EXISTING RESIDUAL SUMMARY")
print("-" * 80)

if RESIDUAL_SUMMARY_FILE.exists():

    residual_summary = pd.read_csv(
        RESIDUAL_SUMMARY_FILE
    )

    print("Residual summary loaded successfully.")

    print("\nDataset Shape:")
    print(residual_summary.shape)

    print("\nAvailable Columns:")
    print(list(residual_summary.columns))

    print("\nExisting Residual Summary:")
    print(
        residual_summary.to_string(
            index=False
        )
    )

else:

    residual_summary = None

    print(
        "Residual summary file was not found."
    )


# ============================================================
# 2. LOAD PREDICTION AUDIT DATA
# ============================================================

print("\n\n2. PREDICTION DATA")
print("-" * 80)

if PREDICTION_FILE.exists():

    predictions = pd.read_csv(
        PREDICTION_FILE
    )

    print("Prediction file loaded successfully.")

    print("\nRows:")
    print(len(predictions))

    print("\nColumns:")
    print(list(predictions.columns))

else:

    predictions = None

    print(
        "Prediction audit file was not found."
    )


# ============================================================
# 3. IDENTIFY ACTUAL RETURN COLUMN
# ============================================================

print("\n\n3. IDENTIFYING ACTUAL RETURN")
print("-" * 80)

actual_candidates = [
    "Actual_Return",
    "Actual Return",
    "Actual",
    "Target_Return",
    "Actual_Returns"
]

actual_column = None

if predictions is not None:

    for column in actual_candidates:

        if column in predictions.columns:

            actual_column = column
            break

print(f"Actual return column: {actual_column}")


# ============================================================
# 4. IDENTIFY PREDICTION COLUMNS
# ============================================================

print("\n\n4. IDENTIFYING MODEL PREDICTIONS")
print("-" * 80)

prediction_columns = []

if predictions is not None:

    for column in predictions.columns:

        column_lower = column.lower()

        if (
            "prediction" in column_lower
            and "actual" not in column_lower
        ):

            prediction_columns.append(
                column
            )

print("Prediction columns identified:")

for column in prediction_columns:

    print(f"- {column}")


# ============================================================
# 5. CALCULATE RESIDUALS
# ============================================================

print("\n\n5. CALCULATING RESIDUALS")
print("-" * 80)

residual_results = []

if (
    predictions is not None
    and actual_column is not None
    and prediction_columns
):

    actual_values = pd.to_numeric(
        predictions[actual_column],
        errors="coerce"
    )

    for prediction_column in prediction_columns:

        predicted_values = pd.to_numeric(
            predictions[prediction_column],
            errors="coerce"
        )

        valid_data = pd.DataFrame({
            "Actual": actual_values,
            "Predicted": predicted_values
        }).dropna()

        residuals = (
            valid_data["Actual"]
            - valid_data["Predicted"]
        )

        model_name = (
            prediction_column
            .replace("_Prediction", "")
            .replace(" Prediction", "")
        )

        results = {

            "Model": model_name,

            "Observations": len(residuals),

            "Mean_Residual": residuals.mean(),

            "Median_Residual": residuals.median(),

            "Residual_Std": residuals.std(),

            "Mean_Absolute_Residual": (
                residuals.abs().mean()
            ),

            "Residual_RMSE": np.sqrt(
                np.mean(residuals ** 2)
            ),

            "Maximum_Absolute_Residual": (
                residuals.abs().max()
            ),

            "Minimum_Residual": (
                residuals.min()
            ),

            "Maximum_Residual": (
                residuals.max()
            ),

            "Positive_Residual_Percentage": (
                (residuals > 0).mean() * 100
            ),

            "Negative_Residual_Percentage": (
                (residuals < 0).mean() * 100
            ),

            "Near_Zero_Residual_Percentage": (
                (residuals.abs() < 0.01).mean() * 100
            )
        }

        residual_results.append(
            results
        )

        print(
            f"\nModel: {model_name}"
        )

        print(
            f"Observations: {len(residuals)}"
        )

        print(
            f"Mean Residual: "
            f"{residuals.mean():.6f}"
        )

        print(
            f"Median Residual: "
            f"{residuals.median():.6f}"
        )

        print(
            f"Residual Standard Deviation: "
            f"{residuals.std():.6f}"
        )

        print(
            f"Mean Absolute Residual: "
            f"{residuals.abs().mean():.6f}"
        )

        print(
            f"Residual RMSE: "
            f"{np.sqrt(np.mean(residuals ** 2)):.6f}"
        )

        # ----------------------------------------------------
        # RESIDUAL INTERPRETATION
        # ----------------------------------------------------

        mean_residual = residuals.mean()

        if mean_residual > 0:

            print(
                "Interpretation: Average residual is positive; "
                "the model tends to underpredict."
            )

        elif mean_residual < 0:

            print(
                "Interpretation: Average residual is negative; "
                "the model tends to overpredict."
            )

        else:

            print(
                "Interpretation: Average residual is approximately zero."
            )


else:

    print(
        "Unable to calculate residuals because required "
        "prediction data or columns were unavailable."
    )


# ============================================================
# 6. CREATE RESIDUAL SUMMARY TABLE
# ============================================================

print("\n\n6. RESIDUAL SUMMARY TABLE")
print("-" * 80)

if residual_results:

    residual_findings = pd.DataFrame(
        residual_results
    )

    print(
        residual_findings.to_string(
            index=False
        )
    )

else:

    residual_findings = pd.DataFrame()


# ============================================================
# 7. IDENTIFY MODEL WITH LOWEST RESIDUAL ERROR
# ============================================================

print("\n\n7. MODEL COMPARISON")
print("-" * 80)

if not residual_findings.empty:

    best_residual_model = residual_findings.loc[
        residual_findings[
            "Mean_Absolute_Residual"
        ].idxmin()
    ]

    best_rmse_residual_model = residual_findings.loc[
        residual_findings[
            "Residual_RMSE"
        ].idxmin()
    ]

    print(
        "\nLowest Mean Absolute Residual:"
    )

    print(
        best_residual_model["Model"]
    )

    print(
        f"Value: "
        f"{best_residual_model['Mean_Absolute_Residual']:.6f}"
    )

    print(
        "\nLowest Residual RMSE:"
    )

    print(
        best_rmse_residual_model["Model"]
    )

    print(
        f"Value: "
        f"{best_rmse_residual_model['Residual_RMSE']:.6f}"
    )


# ============================================================
# 8. EXISTING RESIDUAL AUDIT
# ============================================================

print("\n\n8. EXISTING RESIDUAL AUDIT")
print("-" * 80)

if RESIDUAL_AUDIT_FILE.exists():

    residual_audit = pd.read_csv(
        RESIDUAL_AUDIT_FILE
    )

    print(
        "Residual audit file loaded."
    )

    print(
        "\nShape:"
    )

    print(
        residual_audit.shape
    )

    print(
        "\nColumns:"
    )

    print(
        list(residual_audit.columns)
    )

    print(
        "\nPreview:"
    )

    print(
        residual_audit.head(10).to_string(
            index=False
        )
    )

else:

    print(
        "Residual audit file not found."
    )


# ============================================================
# 9. SCIENTIFIC INTERPRETATION
# ============================================================

print("\n\n9. SCIENTIFIC INTERPRETATION")
print("-" * 80)

print("""
Residual analysis evaluates the difference between actual
returns and model-predicted returns.

Positive residuals indicate that actual returns were higher
than predicted, while negative residuals indicate that actual
returns were lower than predicted.

The mean residual provides information about average prediction
bias, while the residual standard deviation indicates the
dispersion of prediction errors.

A residual mean close to zero does not necessarily indicate
accurate predictions because positive and negative errors
may cancel each other.

Residual analysis should therefore be interpreted together
with MAE, RMSE, baseline comparisons, and other validation
results.

Residual analysis alone does not establish model profitability.
""")


# ============================================================
# 10. SAVE FINDINGS
# ============================================================

print("\n\n10. SAVING RESIDUAL FINDINGS")
print("-" * 80)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "residual_analysis_findings_clean.csv"
)

if not residual_findings.empty:

    residual_findings.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"Saved successfully:\n{OUTPUT_FILE}"
    )

else:

    print(
        "No calculated residual findings were available to save."
    )


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 17.4 COMPLETED")
print("=" * 80)