from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# PHASE 17.3 — EXPLAINABILITY FINDINGS
# SHAP vs RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\KARTHIKENDRA\Desktop\DevPlayground\XAI-VS Code\.XAI"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"

SHAP_FILE = OUTPUT_DIR / "master_feature_importance.csv"

print("=" * 80)
print("PHASE 17.3 — EXPLAINABILITY FINDINGS")
print("=" * 80)


# ============================================================
# 1. LOAD FEATURE IMPORTANCE DATA
# ============================================================

print("\n1. LOADING FEATURE IMPORTANCE DATA")
print("-" * 80)

if not SHAP_FILE.exists():

    raise FileNotFoundError(
        f"Feature importance file not found:\n{SHAP_FILE}"
    )

df = pd.read_csv(SHAP_FILE)

print("File loaded successfully.")

print("\nDataset Shape:")
print(df.shape)

print("\nAvailable Columns:")
print(list(df.columns))

print("\nRaw Data:")
print(df.to_string(index=False))


# ============================================================
# 2. IDENTIFY SHAP AND RF IMPORTANCE COLUMNS
# ============================================================

print("\n\n2. IDENTIFYING IMPORTANCE COLUMNS")
print("-" * 80)

shap_candidates = [
    column for column in df.columns
    if "shap" in column.lower()
]

rf_candidates = [
    column for column in df.columns
    if "random" in column.lower()
    or "forest" in column.lower()
    or "rf" in column.lower()
]

feature_candidates = [
    column for column in df.columns
    if "feature" in column.lower()
]

print("SHAP-related columns:")
print(shap_candidates)

print("\nRandom Forest-related columns:")
print(rf_candidates)

print("\nFeature-related columns:")
print(feature_candidates)


# ============================================================
# 3. AUTOMATIC COLUMN DETECTION
# ============================================================

feature_column = None
shap_column = None
rf_column = None

# Identify feature column
for column in df.columns:

    if column.lower() in [
        "feature",
        "features",
        "feature_name"
    ]:

        feature_column = column
        break


# Identify SHAP column
for column in df.columns:

    column_lower = column.lower()

    if "shap" in column_lower:

        shap_column = column
        break


# Identify Random Forest importance column
for column in df.columns:

    column_lower = column.lower()

    if (
        "random_forest" in column_lower
        or "randomforest" in column_lower
        or "rf_importance" in column_lower
    ):

        rf_column = column
        break


# ============================================================
# 4. VERIFY COLUMN DETECTION
# ============================================================

print("\n\n3. COLUMN DETECTION RESULTS")
print("-" * 80)

print(f"Feature Column: {feature_column}")
print(f"SHAP Column  : {shap_column}")
print(f"RF Column    : {rf_column}")

if feature_column is None:

    raise ValueError(
        "Could not automatically identify the feature column."
    )

if shap_column is None:

    raise ValueError(
        "Could not automatically identify the SHAP importance column."
    )


# ============================================================
# 5. SHAP FEATURE RANKING
# ============================================================

print("\n\n4. SHAP FEATURE RANKING")
print("-" * 80)

shap_df = df[
    [feature_column, shap_column]
].copy()

shap_df.columns = [
    "Feature",
    "SHAP_Importance"
]

shap_df["SHAP_Importance"] = pd.to_numeric(
    shap_df["SHAP_Importance"],
    errors="coerce"
)

shap_df = shap_df.dropna()

shap_df = shap_df.sort_values(
    "SHAP_Importance",
    ascending=False
)

shap_df["SHAP_Rank"] = range(
    1,
    len(shap_df) + 1
)

print("\nTOP 10 SHAP FEATURES:")

print(
    shap_df.head(10).to_string(index=False)
)


# ============================================================
# 6. RANDOM FOREST FEATURE RANKING
# ============================================================

print("\n\n5. RANDOM FOREST FEATURE RANKING")
print("-" * 80)

if rf_column is not None:

    rf_df = df[
        [feature_column, rf_column]
    ].copy()

    rf_df.columns = [
        "Feature",
        "RF_Importance"
    ]

    rf_df["RF_Importance"] = pd.to_numeric(
        rf_df["RF_Importance"],
        errors="coerce"
    )

    rf_df = rf_df.dropna()

    rf_df = rf_df.sort_values(
        "RF_Importance",
        ascending=False
    )

    rf_df["RF_Rank"] = range(
        1,
        len(rf_df) + 1
    )

    print("\nTOP 10 RANDOM FOREST FEATURES:")

    print(
        rf_df.head(10).to_string(index=False)
    )

else:

    print(
        "Random Forest importance column was not "
        "automatically detected."
    )

    rf_df = None


# ============================================================
# 7. COMPARE SHAP AND RF RANKINGS
# ============================================================

print("\n\n6. SHAP VS RANDOM FOREST COMPARISON")
print("-" * 80)

if rf_df is not None:

    comparison_df = pd.merge(
        shap_df,
        rf_df,
        on="Feature",
        how="outer"
    )

    comparison_df = comparison_df.sort_values(
        "SHAP_Rank",
        na_position="last"
    )

    comparison_df["Rank_Difference"] = (
        comparison_df["SHAP_Rank"]
        - comparison_df["RF_Rank"]
    )

    print("\nRANK COMPARISON:")

    print(
        comparison_df.to_string(index=False)
    )

else:

    comparison_df = shap_df.copy()


# ============================================================
# 8. COMMON TOP FEATURES
# ============================================================

print("\n\n7. COMMON TOP FEATURES")
print("-" * 80)

if rf_df is not None:

    top_shap_features = set(
        shap_df.head(10)["Feature"]
    )

    top_rf_features = set(
        rf_df.head(10)["Feature"]
    )

    common_features = (
        top_shap_features
        & top_rf_features
    )

    print("\nFeatures appearing in both Top 10 rankings:")

    for feature in sorted(common_features):

        print(f"- {feature}")

    print(
        f"\nTotal common features: "
        f"{len(common_features)}"
    )

else:

    print(
        "Comparison unavailable because RF importance "
        "was not detected."
    )


# ============================================================
# 9. IDENTIFY TOP SHAP FEATURE
# ============================================================

print("\n\n8. MOST INFLUENTIAL SHAP FEATURE")
print("-" * 80)

if not shap_df.empty:

    top_feature = shap_df.iloc[0]

    print(
        f"Feature: {top_feature['Feature']}"
    )

    print(
        f"Mean Absolute SHAP: "
        f"{top_feature['SHAP_Importance']:.6f}"
    )

    print(
        "\nThis feature had the highest average absolute "
        "SHAP contribution among the features evaluated."
    )


# ============================================================
# 10. SCIENTIFIC INTERPRETATION
# ============================================================

print("\n\n9. SCIENTIFIC INTERPRETATION")
print("-" * 80)

print("""
SHAP importance measures the average magnitude of feature
contributions to model predictions.

A higher mean absolute SHAP value indicates that a feature
had a greater average influence on the model predictions
within the evaluated dataset.

Random Forest feature importance and SHAP importance are
different measures and may produce different rankings.

Feature importance does not establish causality, independent
predictive value, or financial significance.

The findings describe model behavior rather than proving
that the features cause future market returns.
""")


# ============================================================
# 11. SAVE EXPLAINABILITY FINDINGS
# ============================================================

print("\n\n10. SAVING FINDINGS")
print("-" * 80)

SHAP_OUTPUT = OUTPUT_DIR / "shap_findings_clean.csv"

shap_df.to_csv(
    SHAP_OUTPUT,
    index=False
)

print(f"SHAP findings saved:\n{SHAP_OUTPUT}")


if rf_df is not None:

    RF_OUTPUT = OUTPUT_DIR / "rf_importance_findings_clean.csv"

    rf_df.to_csv(
        RF_OUTPUT,
        index=False
    )

    print(
        f"\nRandom Forest findings saved:\n{RF_OUTPUT}"
    )


if rf_df is not None:

    COMPARISON_OUTPUT = (
        OUTPUT_DIR
        / "shap_rf_comparison_findings.csv"
    )

    comparison_df.to_csv(
        COMPARISON_OUTPUT,
        index=False
    )

    print(
        f"\nComparison findings saved:\n"
        f"{COMPARISON_OUTPUT}"
    )


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 80)
print("PHASE 17.3 COMPLETED")
print("=" * 80)