
import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler, LabelEncoder
from torch.utils.data import TensorDataset, DataLoader


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

test_df = pd.read_csv(
    "outputs/fusion/test_features.csv"
)

train_df = pd.read_csv(
    "outputs/fusion/train_features.csv"
)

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

RELIABILITY_FEATURES = [
    "mask_area_ratio",
    "component_count",
    "largest_component_ratio",
    "mean_probability",
    "mean_confidence",
    "mean_entropy"
]

# --------------------------------------------------
# 2. LOAD SAVED MODEL
# --------------------------------------------------

checkpoint = torch.load(
    "checkpoints/fusion/reliability_guided_fusion.pth",
    map_location="cpu",
    weights_only=False
)

classes = checkpoint["classes"]

encoder = LabelEncoder()
encoder.classes_ = np.array(classes)

y_true = encoder.transform(test_df["label"])

image_scaler = StandardScaler()
mask_scaler = StandardScaler()

image_scaler.mean_ = checkpoint["image_scaler_mean"]
image_scaler.scale_ = checkpoint["image_scaler_scale"]
image_scaler.var_ = image_scaler.scale_ ** 2
image_scaler.n_features_in_ = 512

mask_scaler.mean_ = checkpoint["mask_scaler_mean"]
mask_scaler.scale_ = checkpoint["mask_scaler_scale"]
mask_scaler.var_ = mask_scaler.scale_ ** 2
mask_scaler.n_features_in_ = 10

X_img = image_scaler.transform(
    test_df[IMAGE_FEATURES]
)

X_mask = mask_scaler.transform(
    test_df[MASK_FEATURES]
)

indices = [
    MASK_FEATURES.index(f)
    for f in RELIABILITY_FEATURES
]

X_rel = X_mask[:, indices]


# --------------------------------------------------
# 3. RECREATE MODEL
# --------------------------------------------------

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

        fused = image_embedding + gate * morphology_embedding

        output = self.classifier(fused)

        return output, gate


model = ReliabilityGuidedFusion(len(classes))

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# --------------------------------------------------
# 4. PREDICTIONS
# --------------------------------------------------

dataset = TensorDataset(
    torch.tensor(X_img, dtype=torch.float32),
    torch.tensor(X_mask, dtype=torch.float32),
    torch.tensor(X_rel, dtype=torch.float32)
)

loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=False
)

predictions = []
gates = []

with torch.no_grad():

    for image, mask, reliability in loader:

        output, gate = model(
            image,
            mask,
            reliability
        )

        predictions.extend(
            output.argmax(dim=1).numpy()
        )

        gates.extend(
            gate.numpy().flatten()
        )


# --------------------------------------------------
# 5. OVERALL METRICS
# --------------------------------------------------

print("\nOVERALL MODEL PERFORMANCE")

print(
    "Accuracy:",
    round(accuracy_score(y_true, predictions), 4)
)

print(
    "Macro F1:",
    round(
        f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        ),
        4
    )
)

print(
    "Weighted F1:",
    round(
        f1_score(
            y_true,
            predictions,
            average="weighted",
            zero_division=0
        ),
        4
    )
)


# --------------------------------------------------
# 6. PER-CLASS METRICS
# --------------------------------------------------

report = classification_report(
    y_true,
    predictions,
    labels=np.arange(len(classes)),
    target_names=classes,
    output_dict=True,
    zero_division=0
)

class_results = []

for class_name in classes:

    class_results.append({
        "class": class_name,
        "precision": report[class_name]["precision"],
        "recall": report[class_name]["recall"],
        "f1_score": report[class_name]["f1-score"],
        "support": report[class_name]["support"]
    })

class_df = pd.DataFrame(class_results)

print("\nPER-CLASS PERFORMANCE")
print(class_df.to_string(index=False))


# --------------------------------------------------
# 7. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_true,
    predictions,
    labels=np.arange(len(classes))
)

cm_df = pd.DataFrame(
    cm,
    index=classes,
    columns=classes
)

print("\nCONFUSION MATRIX")
print(cm_df)


# --------------------------------------------------
# 8. GATE ANALYSIS
# --------------------------------------------------

gate_df = pd.DataFrame({
    "true_class": encoder.inverse_transform(y_true),
    "gate_value": gates
})

print("\nGATE STATISTICS BY CLASS")

print(
    gate_df.groupby("true_class")["gate_value"]
    .agg(["mean", "std", "min", "max", "count"])
)


# --------------------------------------------------
# 9. SAVE OUTPUTS
# --------------------------------------------------

os.makedirs("outputs/fusion", exist_ok=True)

class_df.to_csv(
    "outputs/fusion/reliability_per_class.csv",
    index=False
)

cm_df.to_csv(
    "outputs/fusion/reliability_confusion_matrix.csv"
)

gate_df.to_csv(
    "outputs/fusion/reliability_gate_analysis.csv",
    index=False
)

print("\nAll comparison files saved successfully.")
