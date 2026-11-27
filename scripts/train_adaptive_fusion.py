
import os
import copy
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
EPOCHS = 40
BATCH_SIZE = 128
LEARNING_RATE = 0.001
PATIENCE = 7

DEVICE = torch.device("cpu")

BASE = "outputs/fusion"
MODEL_DIR = "checkpoints/fusion"

os.makedirs(MODEL_DIR, exist_ok=True)

torch.set_num_threads(2)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


set_seed(SEED)

CLASSES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]

LABEL_TO_ID = {
    label: index
    for index, label in enumerate(CLASSES)
}

IMAGE_COLUMNS = [
    f"img_feature_{i}"
    for i in range(512)
]

MASK_COLUMNS = [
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
# 2. LOAD TRAIN AND VALIDATION DATA
# ============================================================

print("\nLoading training and validation datasets...")

train_df = pd.read_csv(
    f"{BASE}/train_features.csv"
)

val_df = pd.read_csv(
    f"{BASE}/validation_features.csv"
)

print("Training:", train_df.shape)
print("Validation:", val_df.shape)

assert set(train_df["label"]) == set(CLASSES)
assert set(val_df["label"]) == set(CLASSES)


# ============================================================
# 3. PREPARE FEATURES
# ============================================================

X_train_img = train_df[IMAGE_COLUMNS].to_numpy(
    dtype=np.float32
)

X_val_img = val_df[IMAGE_COLUMNS].to_numpy(
    dtype=np.float32
)

X_train_mask = train_df[MASK_COLUMNS].to_numpy(
    dtype=np.float32
)

X_val_mask = val_df[MASK_COLUMNS].to_numpy(
    dtype=np.float32
)

y_train = train_df["label"].map(
    LABEL_TO_ID
).to_numpy(dtype=np.int64)

y_val = val_df["label"].map(
    LABEL_TO_ID
).to_numpy(dtype=np.int64)


# ============================================================
# 4. STANDARDIZATION - FIT ON TRAIN ONLY
# ============================================================

print("\nStandardizing features...")

image_scaler = StandardScaler()

X_train_img = image_scaler.fit_transform(
    X_train_img
).astype(np.float32)

X_val_img = image_scaler.transform(
    X_val_img
).astype(np.float32)


mask_scaler = StandardScaler()

X_train_mask = mask_scaler.fit_transform(
    X_train_mask
).astype(np.float32)

X_val_mask = mask_scaler.transform(
    X_val_mask
).astype(np.float32)


# Combined features for standard fusion

X_train_combined = np.concatenate(
    [X_train_img, X_train_mask],
    axis=1
)

X_val_combined = np.concatenate(
    [X_val_img, X_val_mask],
    axis=1
)


# ============================================================
# 5. CLASS WEIGHTS
# ============================================================

class_counts = np.bincount(
    y_train,
    minlength=len(CLASSES)
)

class_weights = (
    len(y_train) /
    (len(CLASSES) * class_counts)
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)

print("\nClass weights:")

for name, weight in zip(CLASSES, class_weights):
    print(name, round(weight.item(), 3))


# ============================================================
# 6. PYTORCH DATA LOADERS
# ============================================================

def make_loader(X, y, shuffle):

    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long)
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0
    )


train_image_loader = make_loader(
    X_train_img,
    y_train,
    True
)

val_image_loader = make_loader(
    X_val_img,
    y_val,
    False
)

train_combined_loader = make_loader(
    X_train_combined,
    y_train,
    True
)

val_combined_loader = make_loader(
    X_val_combined,
    y_val,
    False
)


class FusionDataset(torch.utils.data.Dataset):

    def __init__(self, images, masks, labels):

        self.images = torch.tensor(
            images,
            dtype=torch.float32
        )

        self.masks = torch.tensor(
            masks,
            dtype=torch.float32
        )

        self.labels = torch.tensor(
            labels,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        return (
            self.images[index],
            self.masks[index],
            self.labels[index]
        )


train_adaptive_loader = DataLoader(
    FusionDataset(
        X_train_img,
        X_train_mask,
        y_train
    ),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_adaptive_loader = DataLoader(
    FusionDataset(
        X_val_img,
        X_val_mask,
        y_val
    ),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# 7. MODEL 1: IMAGE-ONLY CLASSIFIER
# ============================================================

class ImageOnlyModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.35),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(128, 7)
        )

    def forward(self, x):

        return self.network(x)


# ============================================================
# 8. MODEL 2: STANDARD FEATURE FUSION
# ============================================================

class StandardFusionModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(522, 256),
            nn.ReLU(),
            nn.Dropout(0.35),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(128, 7)
        )

    def forward(self, x):

        return self.network(x)


# ============================================================
# 9. MODEL 3: RELIABILITY-AWARE ADAPTIVE FUSION
# ============================================================

class AdaptiveFusionModel(nn.Module):

    def __init__(self):

        super().__init__()

        # Image feature branch

        self.image_branch = nn.Sequential(

            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.25)
        )

        # Mask morphology feature branch

        self.mask_branch = nn.Sequential(

            nn.Linear(10, 64),
            nn.ReLU(),

            nn.Linear(64, 128),
            nn.ReLU()
        )

        # Adaptive reliability gate

        self.reliability_gate = nn.Sequential(

            nn.Linear(10, 32),
            nn.ReLU(),

            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        # Final classification branch

        self.classifier = nn.Sequential(

            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(128, 7)
        )

    def forward(self, image_features, mask_features):

        image_embedding = self.image_branch(
            image_features
        )

        mask_embedding = self.mask_branch(
            mask_features
        )

        gate = self.reliability_gate(
            mask_features
        )

        # Adaptive feature fusion

        fused_features = (
            image_embedding +
            gate * mask_embedding
        )

        logits = self.classifier(
            fused_features
        )

        return logits, gate


# ============================================================
# 10. TRAINING AND VALIDATION FUNCTIONS
# ============================================================

def get_predictions(model, loader, model_type):

    model.eval()

    predictions = []
    actuals = []

    with torch.inference_mode():

        for batch in loader:

            if model_type == "adaptive":

                images, masks, labels = batch

                images = images.to(DEVICE)
                masks = masks.to(DEVICE)

                logits, gate = model(
                    images,
                    masks
                )

            else:

                features, labels = batch

                features = features.to(DEVICE)

                logits = model(features)

            predicted = logits.argmax(dim=1)

            predictions.extend(
                predicted.cpu().numpy()
            )

            actuals.extend(
                labels.numpy()
            )

    return (
        np.array(actuals),
        np.array(predictions)
    )


def train_model(
    model,
    train_loader,
    val_loader,
    model_name,
    model_type
):

    print("\n" + "=" * 60)
    print("TRAINING:", model_name)
    print("=" * 60)

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    best_macro_f1 = -1
    best_state = None
    patience_counter = 0

    history = []

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        for batch in train_loader:

            optimizer.zero_grad()

            if model_type == "adaptive":

                images, masks, labels = batch

                images = images.to(DEVICE)
                masks = masks.to(DEVICE)
                labels = labels.to(DEVICE)

                logits, gate = model(
                    images,
                    masks
                )

            else:

                features, labels = batch

                features = features.to(DEVICE)
                labels = labels.to(DEVICE)

                logits = model(features)

            loss = criterion(
                logits,
                labels
            )

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

        # Validation

        actual, predicted = get_predictions(
            model,
            val_loader,
            model_type
        )

        val_accuracy = accuracy_score(
            actual,
            predicted
        )

        val_macro_f1 = f1_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        )

        val_weighted_f1 = f1_score(
            actual,
            predicted,
            average="weighted",
            zero_division=0
        )

        average_loss = (
            running_loss /
            len(train_loader)
        )

        history.append({

            "epoch": epoch + 1,

            "train_loss": average_loss,

            "val_accuracy": val_accuracy,

            "val_macro_f1": val_macro_f1,

            "val_weighted_f1": val_weighted_f1
        })

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Loss: {average_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f} | "
            f"Val Macro-F1: {val_macro_f1:.4f}"
        )

        # Early stopping using validation macro-F1

        if val_macro_f1 > best_macro_f1:

            best_macro_f1 = val_macro_f1

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print("Early stopping triggered.")

            break

    if best_state is None:

        raise RuntimeError(
            f"No valid checkpoint produced for {model_name}"
        )

    model.load_state_dict(best_state)

    checkpoint_path = os.path.join(
        MODEL_DIR,
        f"{model_name}.pth"
    )

    torch.save(
        best_state,
        checkpoint_path
    )

    history_path = os.path.join(
        BASE,
        f"{model_name}_history.csv"
    )

    pd.DataFrame(history).to_csv(
        history_path,
        index=False
    )

    print("\nBest validation Macro-F1:", best_macro_f1)

    print("Saved:", checkpoint_path)

    return model


# ============================================================
# 11. TRAIN ALL THREE MODELS
# ============================================================

image_model = train_model(

    ImageOnlyModel(),

    train_image_loader,

    val_image_loader,

    "image_only",

    "image"
)


fusion_model = train_model(

    StandardFusionModel(),

    train_combined_loader,

    val_combined_loader,

    "standard_fusion",

    "standard"
)


adaptive_model = train_model(

    AdaptiveFusionModel(),

    train_adaptive_loader,

    val_adaptive_loader,

    "adaptive_fusion",

    "adaptive"
)


# ============================================================
# 12. LOAD TEST DATA ONLY AFTER TRAINING IS COMPLETE
# ============================================================

print("\nLoading untouched test dataset for final evaluation...")

test_df = pd.read_csv(
    f"{BASE}/test_features.csv"
)

X_test_img = test_df[IMAGE_COLUMNS].to_numpy(
    dtype=np.float32
)

X_test_mask = test_df[MASK_COLUMNS].to_numpy(
    dtype=np.float32
)

y_test = test_df["label"].map(
    LABEL_TO_ID
).to_numpy(dtype=np.int64)

# Use scalers fitted on training data only

X_test_img = image_scaler.transform(
    X_test_img
).astype(np.float32)

X_test_mask = mask_scaler.transform(
    X_test_mask
).astype(np.float32)

X_test_combined = np.concatenate(
    [X_test_img, X_test_mask],
    axis=1
)

test_image_loader = make_loader(
    X_test_img,
    y_test,
    False
)

test_combined_loader = make_loader(
    X_test_combined,
    y_test,
    False
)

test_adaptive_loader = DataLoader(

    FusionDataset(
        X_test_img,
        X_test_mask,
        y_test
    ),

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0
)


# ============================================================
# 13. FINAL TEST EVALUATION
# ============================================================

test_models = {

    "Image Only": (
        image_model,
        test_image_loader,
        "image"
    ),

    "Standard Fusion": (
        fusion_model,
        test_combined_loader,
        "standard"
    ),

    "Adaptive Fusion": (
        adaptive_model,
        test_adaptive_loader,
        "adaptive"
    )
}

summary = []

for name, (model, loader, model_type) in test_models.items():

    actual, predicted = get_predictions(
        model,
        loader,
        model_type
    )

    accuracy = accuracy_score(
        actual,
        predicted
    )

    macro_f1 = f1_score(
        actual,
        predicted,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        actual,
        predicted,
        average="weighted",
        zero_division=0
    )

    summary.append({

        "Model": name,

        "Accuracy": accuracy,

        "Macro_F1": macro_f1,

        "Weighted_F1": weighted_f1
    })

    print("\n" + "=" * 60)

    print("FINAL TEST RESULTS:", name)

    print("=" * 60)

    print(
        classification_report(
            actual,
            predicted,
            labels=list(range(7)),
            target_names=CLASSES,
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=list(range(7))
    )

    pd.DataFrame(
        matrix,
        index=CLASSES,
        columns=CLASSES
    ).to_csv(
        f"{BASE}/{model_type}_test_confusion_matrix.csv"
    )


# ============================================================
# 14. SAVE COMPARISON
# ============================================================

summary_df = pd.DataFrame(summary)

summary_path = (
    f"{BASE}/fusion_model_comparison.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(
    summary_df.to_string(index=False)
)

print("\nSaved comparison:", summary_path)


# ============================================================
# 15. ADAPTIVE GATE ANALYSIS
# ============================================================

adaptive_model.eval()

all_gates = []

with torch.inference_mode():

    for images, masks, labels in test_adaptive_loader:

        logits, gates = adaptive_model(
            images.to(DEVICE),
            masks.to(DEVICE)
        )

        all_gates.extend(
            gates.cpu().numpy().flatten()
        )

gate_values = np.array(all_gates)

print("\n" + "=" * 60)
print("ADAPTIVE GATE ANALYSIS")
print("=" * 60)

print("Mean gate:", gate_values.mean())
print("Standard deviation:", gate_values.std())
print("Minimum gate:", gate_values.min())
print("Maximum gate:", gate_values.max())

print("\nTraining and evaluation completed.")
