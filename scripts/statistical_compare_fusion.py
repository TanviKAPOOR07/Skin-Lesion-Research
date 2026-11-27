
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
N_BOOTSTRAP = 2000
DEVICE = torch.device("cpu")

TRAIN_FILE = "outputs/fusion/train_features.csv"
TEST_FILE = "outputs/fusion/test_features.csv"

ADAPTIVE_CHECKPOINT = (
    "checkpoints/fusion/adaptive_fusion.pth"
)

RELIABILITY_CHECKPOINT = (
    "checkpoints/fusion/reliability_guided_fusion.pth"
)

OUTPUT_DIR = "outputs/fusion/statistical_comparison"
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# 2. FEATURE DEFINITIONS
# ============================================================

IMAGE_FEATURES = [
    f"img_feature_{i}" for i in range(512)
]

MASK_FEATURES = [
    "mask_area",
    "mask_area_ratio",
    "mask_perimeter",
    "mask_compactness",
    "boundary_irregularity",
    "component_count",
    "largest_component_ratio",
    "mean_probability",
    "mean_confidence",
    "mean_entropy"
]


# ============================================================
# 3. LOAD DATA
# ============================================================

print("Loading datasets...")

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

required = (
    IMAGE_FEATURES
    + MASK_FEATURES
    + ["label", "lesion_id", "image_id"]
)

for name, df in [
    ("Training", train_df),
    ("Test", test_df)
]:
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} dataset missing columns: {sorted(missing)}"
        )

    if df[required].isnull().any().any():
        raise ValueError(
            f"{name} dataset contains missing values."
        )

print("Training rows:", len(train_df))
print("Test rows:", len(test_df))
print("Unique test lesions:", test_df["lesion_id"].nunique())


# ============================================================
# 4. PREPROCESSING
# ============================================================

print("\nPreparing features...")

# Adaptive Fusion used training-fitted StandardScalers.
adaptive_image_scaler = StandardScaler()
adaptive_mask_scaler = StandardScaler()

X_img_train_adaptive = adaptive_image_scaler.fit_transform(
    train_df[IMAGE_FEATURES].to_numpy()
)

X_mask_train_adaptive = adaptive_mask_scaler.fit_transform(
    train_df[MASK_FEATURES].to_numpy()
)

X_img_test_adaptive = adaptive_image_scaler.transform(
    test_df[IMAGE_FEATURES].to_numpy()
)

X_mask_test_adaptive = adaptive_mask_scaler.transform(
    test_df[MASK_FEATURES].to_numpy()
)


# Reliability-Guided Fusion saved its own scaler parameters.
reliability_checkpoint = torch.load(
    RELIABILITY_CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

X_img_test_reliability = (
    test_df[IMAGE_FEATURES].to_numpy()
    - reliability_checkpoint["image_scaler_mean"]
) / reliability_checkpoint["image_scaler_scale"]

X_mask_test_reliability = (
    test_df[MASK_FEATURES].to_numpy()
    - reliability_checkpoint["mask_scaler_mean"]
) / reliability_checkpoint["mask_scaler_scale"]

reliability_features = reliability_checkpoint[
    "reliability_features"
]

reliability_indices = [
    MASK_FEATURES.index(feature)
    for feature in reliability_features
]

X_rel_test = X_mask_test_reliability[
    :, reliability_indices
]


# ============================================================
# 5. LABEL ENCODING
# ============================================================

encoder = LabelEncoder()

y_train = encoder.fit_transform(
    train_df["label"].to_numpy()
)

y_true = encoder.transform(
    test_df["label"].to_numpy()
)

classes = encoder.classes_.tolist()

if classes != reliability_checkpoint["classes"]:
    raise ValueError(
        "Class order mismatch between the two models."
    )

print("Classes:", classes)


# ============================================================
# 6. ADAPTIVE FUSION ARCHITECTURE
# ============================================================

class AdaptiveFusionModel(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.image_branch = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU()
        )

        self.mask_branch = nn.Sequential(
            nn.Linear(10, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU()
        )

        self.reliability_gate = nn.Sequential(
            nn.Linear(10, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        self.classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, num_classes)
        )

    def forward(self, image, mask):

        image_embedding = self.image_branch(image)

        mask_embedding = self.mask_branch(mask)

        gate = self.reliability_gate(mask)

        fused = (
            image_embedding
            + gate * mask_embedding
        )

        return self.classifier(fused)


# ============================================================
# 7. RELIABILITY-GUIDED ARCHITECTURE
# ============================================================

class ReliabilityGuidedFusion(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.image_branch = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        self.morphology_branch = nn.Sequential(
            nn.Linear(10, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 128),
            nn.ReLU()
        )

        self.reliability_branch = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

        self.classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, num_classes)
        )

    def forward(self, image, mask, reliability):

        image_embedding = self.image_branch(image)

        morphology_embedding = self.morphology_branch(mask)

        gate = self.reliability_branch(reliability)

        fused = (
            image_embedding
            + gate * morphology_embedding
        )

        return self.classifier(fused)


# ============================================================
# 8. LOAD BOTH MODELS
# ============================================================

print("\nLoading Adaptive Fusion...")

adaptive_checkpoint = torch.load(
    ADAPTIVE_CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)

adaptive_model = AdaptiveFusionModel(
    num_classes=len(classes)
)

adaptive_model.load_state_dict(
    adaptive_checkpoint,
    strict=True
)

adaptive_model.to(DEVICE)
adaptive_model.eval()


print("Loading Reliability-Guided Fusion...")

reliability_model = ReliabilityGuidedFusion(
    num_classes=len(classes)
)

reliability_model.load_state_dict(
    reliability_checkpoint["model_state_dict"],
    strict=True
)

reliability_model.to(DEVICE)
reliability_model.eval()

print("Both models loaded successfully.")


# ============================================================
# 9. GENERATE PREDICTIONS
# ============================================================

print("\nGenerating test predictions...")

with torch.no_grad():

    adaptive_logits = adaptive_model(
        torch.tensor(
            X_img_test_adaptive,
            dtype=torch.float32
        ),
        torch.tensor(
            X_mask_test_adaptive,
            dtype=torch.float32
        )
    )

    reliability_logits = reliability_model(
        torch.tensor(
            X_img_test_reliability,
            dtype=torch.float32
        ),
        torch.tensor(
            X_mask_test_reliability,
            dtype=torch.float32
        ),
        torch.tensor(
            X_rel_test,
            dtype=torch.float32
        )
    )

adaptive_predictions = (
    adaptive_logits.argmax(dim=1).numpy()
)

reliability_predictions = (
    reliability_logits.argmax(dim=1).numpy()
)


# ============================================================
# 10. OVERALL METRICS
# ============================================================

def calculate_metrics(y, predictions):

    return {
        "accuracy": accuracy_score(y, predictions),
        "macro_f1": f1_score(
            y, predictions,
            average="macro",
            zero_division=0
        ),
        "weighted_f1": f1_score(
            y, predictions,
            average="weighted",
            zero_division=0
        )
    }


adaptive_metrics = calculate_metrics(
    y_true,
    adaptive_predictions
)

reliability_metrics = calculate_metrics(
    y_true,
    reliability_predictions
)

print("\n" + "=" * 65)
print("PAIRED MODEL COMPARISON")
print("=" * 65)

comparison = pd.DataFrame([
    {
        "model": "Adaptive Fusion",
        **adaptive_metrics
    },
    {
        "model": "Reliability-Guided Fusion",
        **reliability_metrics
    }
])

print(comparison.to_string(index=False))


# ============================================================
# 11. PER-CLASS COMPARISON
# ============================================================

adaptive_report = classification_report(
    y_true,
    adaptive_predictions,
    labels=np.arange(len(classes)),
    target_names=classes,
    output_dict=True,
    zero_division=0
)

reliability_report = classification_report(
    y_true,
    reliability_predictions,
    labels=np.arange(len(classes)),
    target_names=classes,
    output_dict=True,
    zero_division=0
)

per_class = []

for class_name in classes:

    adaptive_f1 = adaptive_report[class_name]["f1-score"]

    reliability_f1 = reliability_report[class_name]["f1-score"]

    per_class.append({
        "class": class_name,
        "adaptive_f1": adaptive_f1,
        "reliability_guided_f1": reliability_f1,
        "difference": reliability_f1 - adaptive_f1,
        "support": adaptive_report[class_name]["support"]
    })

per_class_df = pd.DataFrame(per_class)

print("\nPER-CLASS F1 COMPARISON")
print(per_class_df.to_string(index=False))


# ============================================================
# 12. LESION-LEVEL PAIRED BOOTSTRAP
# ============================================================

print("\nStarting lesion-level paired bootstrap...")

lesion_ids = test_df["lesion_id"].to_numpy()

unique_lesions = pd.unique(lesion_ids)

lesion_indices = {
    lesion: np.flatnonzero(lesion_ids == lesion)
    for lesion in unique_lesions
}

bootstrap_differences = []
bootstrap_accuracy_differences = []

for iteration in range(N_BOOTSTRAP):

    sampled_lesions = np.random.choice(
        unique_lesions,
        size=len(unique_lesions),
        replace=True
    )

    # Include all images belonging to each sampled lesion.
    sampled_indices = np.concatenate([
        lesion_indices[lesion]
        for lesion in sampled_lesions
    ])

    y_sample = y_true[sampled_indices]

    adaptive_sample = adaptive_predictions[sampled_indices]

    reliability_sample = reliability_predictions[sampled_indices]

    adaptive_f1 = f1_score(
        y_sample,
        adaptive_sample,
        average="macro",
        zero_division=0
    )

    reliability_f1 = f1_score(
        y_sample,
        reliability_sample,
        average="macro",
        zero_division=0
    )

    adaptive_accuracy = accuracy_score(
        y_sample,
        adaptive_sample
    )

    reliability_accuracy = accuracy_score(
        y_sample,
        reliability_sample
    )

    bootstrap_differences.append(
        reliability_f1 - adaptive_f1
    )

    bootstrap_accuracy_differences.append(
        reliability_accuracy - adaptive_accuracy
    )

    if (iteration + 1) % 500 == 0:
        print(
            f"Bootstrap {iteration + 1}/{N_BOOTSTRAP}"
        )


# ============================================================
# 13. CONFIDENCE INTERVALS
# ============================================================

bootstrap_differences = np.array(
    bootstrap_differences
)

bootstrap_accuracy_differences = np.array(
    bootstrap_accuracy_differences
)

f1_ci = np.percentile(
    bootstrap_differences,
    [2.5, 97.5]
)

accuracy_ci = np.percentile(
    bootstrap_accuracy_differences,
    [2.5, 97.5]
)

f1_probability_positive = np.mean(
    bootstrap_differences > 0
)

accuracy_probability_positive = np.mean(
    bootstrap_accuracy_differences > 0
)

print("\n" + "=" * 65)
print("LESION-LEVEL PAIRED BOOTSTRAP RESULTS")
print("=" * 65)

print(
    "Macro-F1 difference (Reliability - Adaptive):",
    round(
        reliability_metrics["macro_f1"]
        - adaptive_metrics["macro_f1"],
        5
    )
)

print(
    "Macro-F1 difference 95% CI:",
    np.round(f1_ci, 5)
)

print(
    "Bootstrap proportion with positive Macro-F1 difference:",
    round(f1_probability_positive, 4)
)

print(
    "Accuracy difference (Reliability - Adaptive):",
    round(
        reliability_metrics["accuracy"]
        - adaptive_metrics["accuracy"],
        5
    )
)

print(
    "Accuracy difference 95% CI:",
    np.round(accuracy_ci, 5)
)

print(
    "Bootstrap proportion with positive accuracy difference:",
    round(accuracy_probability_positive, 4)
)


# ============================================================
# 14. SAVE RESULTS
# ============================================================

comparison.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "overall_model_comparison.csv"
    ),
    index=False
)

per_class_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "per_class_comparison.csv"
    ),
    index=False
)

predictions_df = pd.DataFrame({
    "image_id": test_df["image_id"],
    "lesion_id": test_df["lesion_id"],
    "true_label": test_df["label"],
    "adaptive_prediction": encoder.inverse_transform(
        adaptive_predictions
    ),
    "reliability_prediction": encoder.inverse_transform(
        reliability_predictions
    )
})

predictions_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "paired_predictions.csv"
    ),
    index=False
)

bootstrap_df = pd.DataFrame({
    "macro_f1_difference": bootstrap_differences,
    "accuracy_difference": bootstrap_accuracy_differences
})

bootstrap_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "lesion_bootstrap_results.csv"
    ),
    index=False
)

print("\nAll results saved in:", OUTPUT_DIR)
print("Statistical comparison completed.")
