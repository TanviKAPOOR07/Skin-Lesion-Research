
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
EPOCHS = 60
PATIENCE = 10
BATCH_SIZE = 64
LEARNING_RATE = 0.0005
NOISE_STD = 0.10

DEVICE = torch.device("cpu")

TRAIN_FILE = "outputs/fusion/train_features.csv"
VAL_FILE = "outputs/fusion/validation_features.csv"
TEST_FILE = "outputs/fusion/test_features.csv"

CHECKPOINT_DIR = "checkpoints/fusion"
OUTPUT_DIR = "outputs/fusion"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    CHECKPOINT_DIR,
    "reliability_guided_fusion.pth"
)

RESULT_PATH = os.path.join(
    OUTPUT_DIR,
    "reliability_guided_comparison.csv"
)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# 3. FEATURE DEFINITIONS
# ============================================================

# Correct names from your actual CSV.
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


# ============================================================
# 4. LOAD DATASETS
# ============================================================

print("Loading datasets...")

train_df = pd.read_csv(TRAIN_FILE)
val_df = pd.read_csv(VAL_FILE)
test_df = pd.read_csv(TEST_FILE)

required_columns = (
    IMAGE_FEATURES + MASK_FEATURES + ["label"]
)

for name, df in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} dataset is missing columns: "
            f"{sorted(missing)}"
        )

    if df[required_columns].isnull().any().any():
        raise ValueError(
            f"{name} dataset contains missing feature values."
        )

print("Train shape:", train_df.shape)
print("Validation shape:", val_df.shape)
print("Test shape:", test_df.shape)


# ============================================================
# 5. PREPROCESSING
# ============================================================

print("\nPreprocessing features...")

image_scaler = StandardScaler()
mask_scaler = StandardScaler()

# Fit scalers ONLY on training data.
X_img_train = image_scaler.fit_transform(
    train_df[IMAGE_FEATURES].values
)

X_img_val = image_scaler.transform(
    val_df[IMAGE_FEATURES].values
)

X_img_test = image_scaler.transform(
    test_df[IMAGE_FEATURES].values
)


X_mask_train = mask_scaler.fit_transform(
    train_df[MASK_FEATURES].values
)

X_mask_val = mask_scaler.transform(
    val_df[MASK_FEATURES].values
)

X_mask_test = mask_scaler.transform(
    test_df[MASK_FEATURES].values
)


# Select reliability features by their actual positions
# in the ten mask-derived features.
reliability_indices = [
    MASK_FEATURES.index(feature)
    for feature in RELIABILITY_FEATURES
]

X_rel_train = X_mask_train[:, reliability_indices]
X_rel_val = X_mask_val[:, reliability_indices]
X_rel_test = X_mask_test[:, reliability_indices]


# ============================================================
# 6. LABEL ENCODING
# ============================================================

label_encoder = LabelEncoder()

y_train = label_encoder.fit_transform(
    train_df["label"].values
)

y_val = label_encoder.transform(
    val_df["label"].values
)

y_test = label_encoder.transform(
    test_df["label"].values
)

NUM_CLASSES = len(label_encoder.classes_)

print("Classes:", list(label_encoder.classes_))


# ============================================================
# 7. DATA LOADERS
# ============================================================

def make_loader(
    X_img,
    X_mask,
    X_rel,
    y,
    shuffle=False
):

    dataset = TensorDataset(
        torch.tensor(X_img, dtype=torch.float32),
        torch.tensor(X_mask, dtype=torch.float32),
        torch.tensor(X_rel, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long)
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0
    )


train_loader = make_loader(
    X_img_train,
    X_mask_train,
    X_rel_train,
    y_train,
    shuffle=True
)

val_loader = make_loader(
    X_img_val,
    X_mask_val,
    X_rel_val,
    y_val
)

test_loader = make_loader(
    X_img_test,
    X_mask_test,
    X_rel_test,
    y_test
)


# ============================================================
# 8. RELIABILITY-GUIDED FUSION ARCHITECTURE
# ============================================================

class ReliabilityGuidedFusion(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        # Image feature branch: 512 -> 128
        self.image_branch = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(256, 128),
            nn.ReLU()
        )

        # Morphology branch: 10 -> 128
        self.morphology_branch = nn.Sequential(
            nn.Linear(10, 64),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(64, 128),
            nn.ReLU()
        )

        # Reliability branch: 6 -> 1 gate
        self.reliability_branch = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1),
            nn.Sigmoid()
        )

        # Classification head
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

        # Reliability-guided fusion
        fused = (
            image_embedding
            + gate * morphology_embedding
        )

        output = self.classifier(fused)

        return output, gate


model = ReliabilityGuidedFusion(NUM_CLASSES).to(DEVICE)

total_parameters = sum(
    p.numel() for p in model.parameters()
)

print("\nModel parameters:", total_parameters)


# ============================================================
# 9. CLASS-WEIGHTED LOSS
# ============================================================

class_counts = np.bincount(
    y_train,
    minlength=NUM_CLASSES
)

class_weights = (
    len(y_train) /
    (NUM_CLASSES * np.maximum(class_counts, 1))
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)


# ============================================================
# 10. EVALUATION FUNCTION
# ============================================================

def evaluate(model, loader):

    model.eval()

    all_labels = []
    all_predictions = []
    all_gates = []

    with torch.no_grad():

        for image, mask, reliability, labels in loader:

            image = image.to(DEVICE)
            mask = mask.to(DEVICE)
            reliability = reliability.to(DEVICE)

            outputs, gates = model(
                image,
                mask,
                reliability
            )

            predictions = outputs.argmax(dim=1)

            all_labels.extend(labels.numpy())

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_gates.extend(
                gates.cpu().numpy().flatten()
            )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "mean_gate": float(np.mean(all_gates)),
        "gate_std": float(np.std(all_gates))
    }


# ============================================================
# 11. TRAINING
# ============================================================

best_val_f1 = -1.0
best_epoch = 0
patience_counter = 0

print("\nStarting Reliability-Guided Fusion Training...\n")

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    for image, mask, reliability, labels in train_loader:

        image = image.to(DEVICE)
        mask = mask.to(DEVICE)
        reliability = reliability.to(DEVICE)
        labels = labels.to(DEVICE)

        # Feature-level Gaussian noise augmentation.
        noisy_mask = (
            mask
            + torch.randn_like(mask) * NOISE_STD
        )

        # Recompute reliability input from the same
        # perturbed mask feature representation.
        noisy_reliability = noisy_mask[:, reliability_indices]

        optimizer.zero_grad()

        outputs, gates = model(
            image,
            noisy_mask,
            noisy_reliability
        )

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    # Validation uses clean features.
    val_metrics = evaluate(
        model,
        val_loader
    )

    average_loss = (
        running_loss / len(train_loader)
    )

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Loss: {average_loss:.4f} | "
        f"Val Accuracy: {val_metrics['accuracy']:.4f} | "
        f"Val Macro-F1: {val_metrics['macro_f1']:.4f} | "
        f"Gate: {val_metrics['mean_gate']:.4f}"
    )

    # Save the model with the best validation Macro-F1.
    if val_metrics["macro_f1"] > best_val_f1:

        best_val_f1 = val_metrics["macro_f1"]
        best_epoch = epoch + 1
        patience_counter = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "classes": label_encoder.classes_.tolist(),
                "image_scaler_mean": image_scaler.mean_,
                "image_scaler_scale": image_scaler.scale_,
                "mask_scaler_mean": mask_scaler.mean_,
                "mask_scaler_scale": mask_scaler.scale_,
                "best_val_macro_f1": best_val_f1,
                "best_epoch": best_epoch,
                "reliability_features": RELIABILITY_FEATURES,
                "image_features": IMAGE_FEATURES,
                "mask_features": MASK_FEATURES
            },
            MODEL_PATH
        )

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered.")
        break


# ============================================================
# 12. LOAD BEST CHECKPOINT
# ============================================================

print("\nLoading best model checkpoint...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)


# ============================================================
# 13. FINAL TEST EVALUATION
# ============================================================

test_metrics = evaluate(
    model,
    test_loader
)

print("\n" + "=" * 60)
print("RELIABILITY-GUIDED FUSION TEST RESULTS")
print("=" * 60)

print("Best epoch:", checkpoint["best_epoch"])

print(
    f"Best Validation Macro-F1: "
    f"{checkpoint['best_val_macro_f1']:.4f}"
)

print(
    f"Test Accuracy:    {test_metrics['accuracy']:.4f}"
)

print(
    f"Test Macro-F1:    {test_metrics['macro_f1']:.4f}"
)

print(
    f"Test Weighted-F1: {test_metrics['weighted_f1']:.4f}"
)

print(
    f"Mean Gate:        {test_metrics['mean_gate']:.4f}"
)

print(
    f"Gate Std:         {test_metrics['gate_std']:.4f}"
)


# ============================================================
# 14. SAVE RESULTS
# ============================================================

comparison = pd.DataFrame([
    {
        "model": "Reliability-Guided Fusion",
        "best_epoch": checkpoint["best_epoch"],
        "accuracy": test_metrics["accuracy"],
        "macro_f1": test_metrics["macro_f1"],
        "weighted_f1": test_metrics["weighted_f1"],
        "mean_gate": test_metrics["mean_gate"],
        "gate_std": test_metrics["gate_std"]
    }
])

comparison.to_csv(
    RESULT_PATH,
    index=False
)

print("\nModel checkpoint:", MODEL_PATH)
print("Comparison CSV:", RESULT_PATH)

print("\nExperiment completed successfully.")
