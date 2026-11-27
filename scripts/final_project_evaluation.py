
import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

OUTPUT_DIR = Path("outputs/final_evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("FINAL MEDICAL IMAGING PROJECT EVALUATION")
print("=" * 65)


# --------------------------------------------------
# 2. HELPER FUNCTIONS
# --------------------------------------------------

def load_json(path):

    if os.path.exists(path):
        with open(path, "r") as file:
            return json.load(file)

    print("Warning: File not found:", path)
    return None


def load_csv(path):

    if os.path.exists(path):
        return pd.read_csv(path)

    print("Warning: File not found:", path)
    return None


def save_json(data, path):

    with open(path, "w") as file:
        json.dump(data, file, indent=4, default=str)


# --------------------------------------------------
# 3. CLASSIFICATION EVALUATION
# --------------------------------------------------

print("\n1. CLASSIFICATION EVALUATION")

classification_path = (
    "outputs/fusion/ablation/ablation_results.csv"
)

classification_df = load_csv(classification_path)

if classification_df is not None:

    print("\nClassification comparison:")
    print(classification_df.to_string(index=False))

    classification_df.to_csv(
        OUTPUT_DIR / "classification_comparison.csv",
        index=False
    )

    # Save classification summary
    classification_summary = (
        classification_df.to_dict(orient="records")
    )

    save_json(
        classification_summary,
        OUTPUT_DIR / "classification_summary.json"
    )

    print("\nClassification comparison loaded successfully.")

else:

    classification_summary = []

    print("Classification results unavailable.")


# --------------------------------------------------
# 4. SEGMENTATION EVALUATION
# --------------------------------------------------

print("\n2. SEGMENTATION EVALUATION")

segmentation_metrics = {
    "model": "Enhanced ResNet18 U-Net with ASPP and Attention Gates",
    "test_dice": 0.887,
    "test_iou": 0.812,
    "test_split_size": 300,
    "epochs": 3,
    "dataset": "ISIC 2017 official training partition",
    "split_type": "Internal 1400/300/300 split",
    "note": (
        "Internal test results, not official ISIC challenge test results."
    )
}

print("Model:", segmentation_metrics["model"])
print("Test Dice:", segmentation_metrics["test_dice"])
print("Test IoU:", segmentation_metrics["test_iou"])
print("Test samples:", segmentation_metrics["test_split_size"])

save_json(
    segmentation_metrics,
    OUTPUT_DIR / "segmentation_metrics.json"
)


# --------------------------------------------------
# 5. OBJECT DETECTION EVALUATION
# --------------------------------------------------

print("\n3. OBJECT DETECTION EVALUATION")

detection_path = (
    "outputs/detection/improved_retinanet_test_results.json"
)

detection_metrics = load_json(detection_path)

if detection_metrics is not None:

    print(json.dumps(detection_metrics, indent=4))

else:

    detection_metrics = {
        "status": "Results file unavailable"
    }

print(
    "Note: AP50 is a simplified custom estimate, "
    "not standard COCO mAP."
)

save_json(
    detection_metrics,
    OUTPUT_DIR / "detection_metrics.json"
)


# --------------------------------------------------
# 6. TRANSFORMER EVALUATION
# --------------------------------------------------

print("\n4. TRANSFORMER EVALUATION")

transformer_path = (
    "outputs/transformer/test_metrics.json"
)

transformer_metrics = load_json(transformer_path)

if transformer_metrics is not None:

    print(
        "Test Accuracy:",
        transformer_metrics.get("test_accuracy")
    )

    print(
        "Test Macro-F1:",
        transformer_metrics.get("test_macro_f1")
    )

else:

    transformer_metrics = {
        "status": "Transformer results unavailable"
    }

save_json(
    transformer_metrics,
    OUTPUT_DIR / "transformer_metrics.json"
)


# --------------------------------------------------
# 7. VAE EVALUATION
# --------------------------------------------------

print("\n5. VAE EVALUATION")

vae_config = load_json(
    "outputs/vae/vae_config.json"
)

vae_history = load_csv(
    "outputs/vae/training_history.csv"
)

vae_metrics = {
    "model": "Conditional Variational Autoencoder",
    "configuration": vae_config,
    "training_history_available": vae_history is not None,
    "synthetic_samples_per_class": 30,
    "total_synthetic_samples": 90,
    "classes": ["akiec", "df", "vasc"],
    "note": (
        "Synthetic images are experimental outputs. "
        "Their quality and impact on classifier performance "
        "have not been independently validated."
    )
}

if vae_history is not None and len(vae_history) > 0:

    vae_metrics["final_total_loss"] = float(
        vae_history["total_loss"].iloc[-1]
    )

    print(
        "Final VAE loss:",
        vae_metrics["final_total_loss"]
    )

save_json(
    vae_metrics,
    OUTPUT_DIR / "vae_metrics.json"
)


# --------------------------------------------------
# 8. OVERALL MODEL COMPARISON
# --------------------------------------------------

print("\n6. GENERATING MODEL COMPARISON")

comparison_rows = [
    {
        "Component": "Classification",
        "Architecture": "A3 Additive Fusion",
        "Metric": "Accuracy",
        "Value": 0.720475
    },
    {
        "Component": "Classification",
        "Architecture": "A3 Additive Fusion",
        "Metric": "Macro-F1",
        "Value": 0.536142
    },
    {
        "Component": "Segmentation",
        "Architecture": "Enhanced ResNet18 U-Net",
        "Metric": "Dice",
        "Value": 0.887
    },
    {
        "Component": "Segmentation",
        "Architecture": "Enhanced ResNet18 U-Net",
        "Metric": "IoU",
        "Value": 0.812
    },
    {
        "Component": "Detection",
        "Architecture": "RetinaNet",
        "Metric": "Simplified AP50",
        "Value": detection_metrics.get("ap50_simplified")
    },
    {
        "Component": "Transformer",
        "Architecture": "Feature-level Transformer",
        "Metric": "Accuracy",
        "Value": transformer_metrics.get("test_accuracy")
    },
    {
        "Component": "Transformer",
        "Architecture": "Feature-level Transformer",
        "Metric": "Macro-F1",
        "Value": transformer_metrics.get("test_macro_f1")
    }
]

comparison_df = pd.DataFrame(comparison_rows)

comparison_df.to_csv(
    OUTPUT_DIR / "overall_model_comparison.csv",
    index=False
)

print(comparison_df.to_string(index=False))


# --------------------------------------------------
# 9. CLASSIFICATION COMPARISON GRAPH
# --------------------------------------------------

print("\n7. GENERATING CLASSIFICATION GRAPH")

if classification_df is not None:

    # Use the actual column names from the CSV
    model_column = "Model"
    metric_column = "Test_Macro_F1"

    if (
        model_column in classification_df.columns
        and metric_column in classification_df.columns
    ):

        plot_df = classification_df.copy()

        plot_df[metric_column] = pd.to_numeric(
            plot_df[metric_column],
            errors="coerce"
        )

        plot_df = plot_df.dropna(
            subset=[metric_column]
        )

        plt.figure(figsize=(11, 6))

        plt.bar(
            plot_df[model_column].astype(str),
            plot_df[metric_column]
        )

        plt.xlabel("Classification Model")
        plt.ylabel("Test Macro-F1")
        plt.title("Classification Model Comparison")

        plt.xticks(
            rotation=25,
            ha="right"
        )

        plt.grid(
            axis="y",
            alpha=0.3
        )

        plt.tight_layout()

        graph_path = (
            OUTPUT_DIR / "classification_comparison.png"
        )

        plt.savefig(
            graph_path,
            dpi=300
        )

        plt.close()

        print("Classification graph saved:", graph_path)

    else:

        print("Expected CSV columns not found.")
        print("Available columns:", list(classification_df.columns))
        print("Graph skipped.")

else:

    print("Classification graph skipped.")


# --------------------------------------------------
# 10. COMPONENT STATUS
# --------------------------------------------------

print("\n8. FINAL PROJECT SUMMARY")

project_summary = {

    "project": (
        "Medical Imaging Triage and Lesion Analysis Workstation"
    ),

    "components": {
        "classification": "Completed",
        "segmentation": "Completed",
        "object_detection": "Completed",
        "transformer": "Completed",
        "vae": "Completed",
        "mathematical_sandbox": "Completed",
        "neurons_and_mlp": "Completed",
        "optimization_algorithms": "Completed",
        "learning_mechanisms": "Completed"
    },

    "classification_candidate": "A3 Additive Fusion",

    "segmentation_candidate": (
        "Enhanced ResNet18 U-Net"
    ),

    "detection_candidate": "COCO-pretrained RetinaNet",

    "transformer_candidate": (
        "Feature-level Transformer"
    ),

    "generative_candidate": (
        "Conditional Variational Autoencoder"
    ),

    "limitations": [
        "Internal test results are exploratory.",
        "Classification test set has been reused across experiments.",
        "HAM10000 morphology features are derived from predicted masks.",
        "Detection boxes were derived from segmentation masks.",
        "Transformer performance is lower than the fusion candidates.",
        "Synthetic VAE images require quality validation.",
        "RetinaNet AP50 is a simplified custom estimate.",
        "The prototype is not a clinical diagnostic system."
    ]
}

save_json(
    project_summary,
    OUTPUT_DIR / "final_project_summary.json"
)

for component, status in project_summary["components"].items():

    print(f"{component}: {status}")


# --------------------------------------------------
# 11. FINAL REPORT
# --------------------------------------------------

print("\n" + "=" * 65)
print("FINAL PROJECT EVALUATION COMPLETED")
print("=" * 65)

print("\nOutput directory:")
print("outputs/final_evaluation/")

print("\nGenerated files:")

for path in sorted(OUTPUT_DIR.iterdir()):
    print("-", path.name)

print("\nEvaluation report generated successfully.")
