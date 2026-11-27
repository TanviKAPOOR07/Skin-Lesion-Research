
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    roc_auc_score
)

# =========================================================
# 1. CONFIGURATION
# =========================================================

SEED = 42
BATCH_SIZE = 64
DEVICE = torch.device("cpu")

TRAIN_PATH = "outputs/fusion/train_features.csv"
TEST_PATH = "outputs/fusion/test_features.csv"

CHECKPOINT_DIR = "checkpoints/fusion/ablation"

OUTPUT_DIR = "outputs/fusion/ablation/visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)

print("=" * 65)
print("CLASSIFICATION VISUALIZATION")
print("=" * 65)


# =========================================================
# 2. LOAD DATA
# =========================================================

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

image_cols = sorted(
    [c for c in train_df.columns if c.startswith("img_feature_")],
    key=lambda x: int(x.split("_")[-1])
)

mask_cols = [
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

reliability_cols = [
    "mask_area_ratio",
    "component_count",
    "largest_component_ratio",
    "mean_probability",
    "mean_confidence",
    "mean_entropy"
]

classes = sorted(train_df["label"].astype(str).unique())
num_classes = len(classes)

class_to_index = {
    label: index for index, label in enumerate(classes)
}

y_test = np.array([
    class_to_index[label]
    for label in test_df["label"].astype(str)
])

print("Test samples:", len(test_df))
print("Classes:", classes)


# =========================================================
# 3. FEATURE SCALING
# =========================================================

image_scaler = StandardScaler()
mask_scaler = StandardScaler()

X_img_train = image_scaler.fit_transform(
    train_df[image_cols].values
).astype(np.float32)

X_img_test = image_scaler.transform(
    test_df[image_cols].values
).astype(np.float32)

X_mask_train = mask_scaler.fit_transform(
    train_df[mask_cols].values
).astype(np.float32)

X_mask_test = mask_scaler.transform(
    test_df[mask_cols].values
).astype(np.float32)

rel_indices = [
    mask_cols.index(c) for c in reliability_cols
]

X_rel_test = X_mask_test[:, rel_indices]


# =========================================================
# 4. DATASET
# =========================================================

class TestDataset(Dataset):

    def __init__(self, image, mask, reliability):
        self.image = torch.tensor(image, dtype=torch.float32)
        self.mask = torch.tensor(mask, dtype=torch.float32)
        self.reliability = torch.tensor(
            reliability, dtype=torch.float32
        )

    def __len__(self):
        return len(self.image)

    def __getitem__(self, index):
        return (
            self.image[index],
            self.mask[index],
            self.reliability[index]
        )


test_dataset = TestDataset(
    X_img_test,
    X_mask_test,
    X_rel_test
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# =========================================================
# 5. MODEL ARCHITECTURE
# =========================================================

class AblationModel(nn.Module):

    def __init__(self, variant, num_classes):

        super().__init__()

        self.variant = variant

        self.image_branch = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        self.mask_branch = nn.Sequential(
            nn.Linear(10, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 128),
            nn.ReLU()
        )

        self.adaptive_gate = nn.Sequential(
            nn.Linear(10, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        self.reliability_gate = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

        if variant == "A1_ImageOnly":
            input_size = 128
        elif variant == "A2_StandardFusion":
            input_size = 522
        else:
            input_size = 128

        self.classifier = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, image, mask, reliability):

        image_features = self.image_branch(image)
        mask_features = self.mask_branch(mask)

        if self.variant == "A1_ImageOnly":
            fused = image_features

        elif self.variant == "A2_StandardFusion":
            fused = torch.cat([image, mask], dim=1)

        elif self.variant == "A3_AdditiveFusion":
            fused = image_features + mask_features

        elif self.variant == "A4_AdaptiveFusion":
            gate = self.adaptive_gate(mask)
            fused = image_features + gate * mask_features

        elif self.variant == "A5_ReliabilityGuidedFusion":
            gate = self.reliability_gate(reliability)
            fused = image_features + gate * mask_features

        else:
            raise ValueError(variant)

        return self.classifier(fused)


# =========================================================
# 6. LOAD CHECKPOINTS AND GENERATE PROBABILITIES
# =========================================================

variants = [
    "A1_ImageOnly",
    "A2_StandardFusion",
    "A3_AdditiveFusion",
    "A4_AdaptiveFusion",
    "A5_ReliabilityGuidedFusion"
]

all_predictions = {}
all_probabilities = {}

for variant in variants:

    print("\nLoading:", variant)

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"{variant}.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model = AblationModel(
        variant,
        num_classes
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    predictions = []
    probabilities = []

    with torch.no_grad():

        for image, mask, reliability in test_loader:

            outputs = model(
                image.to(DEVICE),
                mask.to(DEVICE),
                reliability.to(DEVICE)
            )

            probs = torch.softmax(outputs, dim=1)

            predictions.extend(
                probs.argmax(dim=1).cpu().numpy()
            )

            probabilities.extend(
                probs.cpu().numpy()
            )

    all_predictions[variant] = np.array(predictions)
    all_probabilities[variant] = np.array(probabilities)

    print("Predictions generated:", len(predictions))


# =========================================================
# 7. PER-CLASS F1 HEATMAP
# =========================================================

f1_matrix = []

for variant in variants:

    _, _, f1_values, _ = precision_recall_fscore_support(
        y_test,
        all_predictions[variant],
        labels=np.arange(num_classes),
        zero_division=0
    )

    f1_matrix.append(f1_values)

f1_matrix = np.array(f1_matrix)

plt.figure(figsize=(11, 6))

image = plt.imshow(
    f1_matrix,
    aspect="auto",
    vmin=0,
    vmax=1
)

plt.colorbar(image, label="F1 Score")

plt.xticks(
    range(num_classes),
    classes
)

plt.yticks(
    range(len(variants)),
    [
        "Image Only",
        "Standard Fusion",
        "Additive Fusion",
        "Adaptive Fusion",
        "Reliability-Guided"
    ]
)

for i in range(len(variants)):
    for j in range(num_classes):
        plt.text(
            j,
            i,
            f"{f1_matrix[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.title("Per-Class F1 Score Comparison")
plt.xlabel("Skin Lesion Class")
plt.ylabel("Model Architecture")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "per_class_f1_heatmap.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 8. A3 CONFUSION MATRIX
# =========================================================

a3_predictions = all_predictions["A3_AdditiveFusion"]

cm = confusion_matrix(
    y_test,
    a3_predictions,
    labels=np.arange(num_classes)
)

fig, ax = plt.subplots(figsize=(9, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
)

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=True
)

plt.title("Confusion Matrix - A3 Additive Fusion")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "a3_confusion_matrix.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 9. ROC CURVES - MULTICLASS ONE-VS-REST
# =========================================================

y_binary = label_binarize(
    y_test,
    classes=np.arange(num_classes)
)

a3_probs = all_probabilities["A3_AdditiveFusion"]

plt.figure(figsize=(10, 8))

roc_rows = []

for i, class_name in enumerate(classes):

    if len(np.unique(y_binary[:, i])) < 2:
        continue

    fpr, tpr, _ = roc_curve(
        y_binary[:, i],
        a3_probs[:, i]
    )

    class_auc = auc(fpr, tpr)

    roc_rows.append({
        "Class": class_name,
        "ROC_AUC": class_auc
    })

    plt.plot(
        fpr,
        tpr,
        label=f"{class_name} (AUC={class_auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Chance"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("One-vs-Rest ROC Curves - A3 Additive Fusion")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "a3_roc_curves.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 10. PRECISION-RECALL CURVES
# =========================================================

plt.figure(figsize=(10, 8))

pr_rows = []

for i, class_name in enumerate(classes):

    precision, recall, _ = precision_recall_curve(
        y_binary[:, i],
        a3_probs[:, i]
    )

    average_precision = average_precision_score(
        y_binary[:, i],
        a3_probs[:, i]
    )

    pr_rows.append({
        "Class": class_name,
        "Average_Precision": average_precision
    })

    plt.plot(
        recall,
        precision,
        label=f"{class_name} (AP={average_precision:.3f})"
    )

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curves - A3 Additive Fusion")
plt.legend(loc="best")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "a3_precision_recall.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 11. SAVE ROC AND PR METRICS
# =========================================================

roc_df = pd.DataFrame(roc_rows)
pr_df = pd.DataFrame(pr_rows)

roc_df.to_csv(
    os.path.join(OUTPUT_DIR, "a3_roc_auc.csv"),
    index=False
)

pr_df.to_csv(
    os.path.join(OUTPUT_DIR, "a3_average_precision.csv"),
    index=False
)

macro_roc_auc = roc_auc_score(
    y_binary,
    a3_probs,
    average="macro"
)

macro_ap = average_precision_score(
    y_binary,
    a3_probs,
    average="macro"
)

summary = pd.DataFrame([{
    "Model": "A3_AdditiveFusion",
    "Macro_ROC_AUC": macro_roc_auc,
    "Macro_Average_Precision": macro_ap
}])

summary.to_csv(
    os.path.join(OUTPUT_DIR, "a3_auc_summary.csv"),
    index=False
)


# =========================================================
# 12. SAVE PREDICTIONS
# =========================================================

prediction_df = pd.DataFrame({
    "image_id": test_df["image_id"],
    "lesion_id": test_df["lesion_id"],
    "true_label": test_df["label"]
})

for variant in variants:

    prediction_df[variant] = [
        classes[index]
        for index in all_predictions[variant]
    ]

prediction_df.to_csv(
    os.path.join(OUTPUT_DIR, "all_model_predictions.csv"),
    index=False
)


# =========================================================
# 13. FINAL REPORT
# =========================================================

print("\n" + "=" * 65)
print("VISUALIZATION COMPLETED")
print("=" * 65)

print("\nA3 Macro ROC-AUC:", round(macro_roc_auc, 4))
print("A3 Macro Average Precision:", round(macro_ap, 4))

print("\nROC AUC BY CLASS:")
print(roc_df.round(4).to_string(index=False))

print("\nAVERAGE PRECISION BY CLASS:")
print(pr_df.round(4).to_string(index=False))

print("\nAll files saved in:")
print(OUTPUT_DIR)
