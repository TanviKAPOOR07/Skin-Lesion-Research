
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ==================================================
# CONFIGURATION
# ==================================================

INPUT_FILE = "outputs/fusion/ablation/ablation_results.csv"
OUTPUT_DIR = "outputs/fusion/ablation/analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("ABLATION STUDY - RESULT ANALYSIS")
print("=" * 60)

# ==================================================
# LOAD RESULTS
# ==================================================

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "Model",
    "Test_Accuracy",
    "Test_Macro_F1",
    "Test_Weighted_F1"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.sort_values(
    "Test_Macro_F1",
    ascending=False
).reset_index(drop=True)

# ==================================================
# FORMAT MODEL NAMES
# ==================================================

name_map = {
    "A1_ImageOnly": "Image Only",
    "A2_StandardFusion": "Standard Fusion",
    "A3_AdditiveFusion": "Additive Fusion",
    "A4_AdaptiveFusion": "Adaptive Fusion",
    "A5_ReliabilityGuidedFusion": "Reliability-Guided"
}

df["Display_Name"] = df["Model"].map(name_map).fillna(df["Model"])

# ==================================================
# BASELINE IMPROVEMENT
# ==================================================

baseline_row = df[df["Model"] == "A1_ImageOnly"]

if baseline_row.empty:
    raise ValueError("Image-only baseline not found.")

baseline = baseline_row.iloc[0]

df["Accuracy_Improvement_pp"] = (
    df["Test_Accuracy"] - baseline["Test_Accuracy"]
) * 100

df["Macro_F1_Improvement_pp"] = (
    df["Test_Macro_F1"] - baseline["Test_Macro_F1"]
) * 100

df["Weighted_F1_Improvement_pp"] = (
    df["Test_Weighted_F1"] - baseline["Test_Weighted_F1"]
) * 100

# ==================================================
# SAVE COMPARISON TABLE
# ==================================================

comparison_columns = [
    "Model",
    "Test_Accuracy",
    "Test_Macro_F1",
    "Test_Weighted_F1",
    "Accuracy_Improvement_pp",
    "Macro_F1_Improvement_pp",
    "Weighted_F1_Improvement_pp"
]

comparison = df[comparison_columns].copy()

comparison.to_csv(
    os.path.join(OUTPUT_DIR, "ablation_comparison.csv"),
    index=False
)

# ==================================================
# GRAPH 1: TEST ACCURACY
# ==================================================

plt.figure(figsize=(10, 6))

plt.bar(
    df["Display_Name"],
    df["Test_Accuracy"]
)

plt.title("Ablation Study: Test Accuracy")
plt.xlabel("Model Architecture")
plt.ylabel("Test Accuracy")
plt.ylim(0, 1)
plt.xticks(rotation=20, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

for i, value in enumerate(df["Test_Accuracy"]):
    plt.text(
        i,
        value + 0.01,
        f"{value:.3f}",
        ha="center"
    )

plt.savefig(
    os.path.join(OUTPUT_DIR, "test_accuracy_comparison.png"),
    dpi=300
)

plt.close()

# ==================================================
# GRAPH 2: MACRO F1
# ==================================================

plt.figure(figsize=(10, 6))

plt.bar(
    df["Display_Name"],
    df["Test_Macro_F1"]
)

plt.title("Ablation Study: Test Macro-F1")
plt.xlabel("Model Architecture")
plt.ylabel("Macro-F1 Score")
plt.ylim(0, 1)
plt.xticks(rotation=20, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

for i, value in enumerate(df["Test_Macro_F1"]):
    plt.text(
        i,
        value + 0.01,
        f"{value:.3f}",
        ha="center"
    )

plt.savefig(
    os.path.join(OUTPUT_DIR, "macro_f1_comparison.png"),
    dpi=300
)

plt.close()

# ==================================================
# GRAPH 3: WEIGHTED F1
# ==================================================

plt.figure(figsize=(10, 6))

plt.bar(
    df["Display_Name"],
    df["Test_Weighted_F1"]
)

plt.title("Ablation Study: Test Weighted-F1")
plt.xlabel("Model Architecture")
plt.ylabel("Weighted-F1 Score")
plt.ylim(0, 1)
plt.xticks(rotation=20, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

for i, value in enumerate(df["Test_Weighted_F1"]):
    plt.text(
        i,
        value + 0.01,
        f"{value:.3f}",
        ha="center"
    )

plt.savefig(
    os.path.join(OUTPUT_DIR, "weighted_f1_comparison.png"),
    dpi=300
)

plt.close()

# ==================================================
# GRAPH 4: MACRO-F1 IMPROVEMENT OVER BASELINE
# ==================================================

improvement_df = df.sort_values(
    "Macro_F1_Improvement_pp",
    ascending=False
)

plt.figure(figsize=(10, 6))

plt.bar(
    improvement_df["Display_Name"],
    improvement_df["Macro_F1_Improvement_pp"]
)

plt.axhline(0, linewidth=1)

plt.title("Macro-F1 Improvement over Image-only Baseline")
plt.xlabel("Model Architecture")
plt.ylabel("Macro-F1 Improvement (percentage points)")
plt.xticks(rotation=20, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

for i, value in enumerate(
    improvement_df["Macro_F1_Improvement_pp"]
):
    plt.text(
        i,
        value + (0.15 if value >= 0 else -0.35),
        f"{value:+.2f}",
        ha="center"
    )

plt.savefig(
    os.path.join(OUTPUT_DIR, "macro_f1_improvement.png"),
    dpi=300
)

plt.close()

# ==================================================
# SAVE TEXT REPORT
# ==================================================

best_macro = df.loc[df["Test_Macro_F1"].idxmax()]
best_accuracy = df.loc[df["Test_Accuracy"].idxmax()]
best_weighted = df.loc[df["Test_Weighted_F1"].idxmax()]

report = f"""
ABLATION STUDY - SUMMARY REPORT

Number of models evaluated: {len(df)}

Best observed Test Macro-F1:
{best_macro['Display_Name']} = {best_macro['Test_Macro_F1']:.4f}

Best observed Test Accuracy:
{best_accuracy['Display_Name']} = {best_accuracy['Test_Accuracy']:.4f}

Best observed Test Weighted-F1:
{best_weighted['Display_Name']} = {best_weighted['Test_Weighted_F1']:.4f}

Image-only baseline:
Accuracy = {baseline['Test_Accuracy']:.4f}
Macro-F1 = {baseline['Test_Macro_F1']:.4f}
Weighted-F1 = {baseline['Test_Weighted_F1']:.4f}

Macro-F1 improvement over image-only:
"""

for _, row in df.iterrows():
    report += (
        f"\n{row['Display_Name']}: "
        f"{row['Macro_F1_Improvement_pp']:+.2f} percentage points"
    )

report += """

INTERPRETATION:
These are observed results from the current experimental test split.
They do not establish statistical significance or clinical validity.
Independent external evaluation is needed before making broader claims.
"""

with open(
    os.path.join(OUTPUT_DIR, "ablation_summary.txt"),
    "w"
) as f:
    f.write(report)

# ==================================================
# DISPLAY RESULTS
# ==================================================

print("\nMODEL COMPARISON:")
print(comparison.round(4).to_string(index=False))

print("\n" + report)

print("\nAll analysis files saved in:")
print(OUTPUT_DIR)

print("\nABLATION ANALYSIS COMPLETED.")
