
import os
import copy
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
EPOCHS = 40
PATIENCE = 7
BATCH_SIZE = 64
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

TRAIN_PATH = "outputs/fusion/train_features.csv"
VAL_PATH = "outputs/fusion/validation_features.csv"
TEST_PATH = "outputs/fusion/test_features.csv"

CHECKPOINT_DIR = "checkpoints/fusion/ablation"
OUTPUT_DIR = "outputs/fusion/ablation"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("=" * 65)
print("ABLATION STUDY - MEDICAL IMAGING TRIAGE PROJECT")
print("=" * 65)
print("Device:", DEVICE)


# ============================================================
# 2. LOAD DATASETS
# ============================================================

print("\nLoading feature datasets...")

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)
test_df = pd.read_csv(TEST_PATH)

image_cols = sorted(
    [
        c for c in train_df.columns
        if c.startswith("img_feature_")
    ],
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

required_cols = image_cols + mask_cols + ["label"]

for name, df in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:
    missing = [
        c for c in required_cols
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} dataset is missing columns: {missing}"
        )

if len(image_cols) != 512:
    raise ValueError(
        f"Expected 512 image features, found {len(image_cols)}"
    )

if len(mask_cols) != 10:
    raise ValueError(
        f"Expected 10 mask features, found {len(mask_cols)}"
    )

print("Train:", train_df.shape)
print("Validation:", val_df.shape)
print("Test:", test_df.shape)
print("Image features:", len(image_cols))
print("Mask features:", len(mask_cols))


# ============================================================
# 3. LABEL ENCODING
# ============================================================

encoder = LabelEncoder()
encoder.fit(train_df["label"].astype(str))

classes = list(encoder.classes_)
num_classes = len(classes)

def encode_labels(df):
    return encoder.transform(
        df["label"].astype(str)
    )

y_train = encode_labels(train_df)
y_val = encode_labels(val_df)
y_test = encode_labels(test_df)

print("\nClasses:", classes)
print("Number of classes:", num_classes)


# ============================================================
# 4. FEATURE SCALING
# ============================================================

print("\nScaling features...")

image_scaler = StandardScaler()
mask_scaler = StandardScaler()

X_img_train = image_scaler.fit_transform(
    train_df[image_cols].values
).astype(np.float32)

X_img_val = image_scaler.transform(
    val_df[image_cols].values
).astype(np.float32)

X_img_test = image_scaler.transform(
    test_df[image_cols].values
).astype(np.float32)


X_mask_train = mask_scaler.fit_transform(
    train_df[mask_cols].values
).astype(np.float32)

X_mask_val = mask_scaler.transform(
    val_df[mask_cols].values
).astype(np.float32)

X_mask_test = mask_scaler.transform(
    test_df[mask_cols].values
).astype(np.float32)


reliability_indices = [
    mask_cols.index(c)
    for c in reliability_cols
]

X_rel_train = X_mask_train[:, reliability_indices]
X_rel_val = X_mask_val[:, reliability_indices]
X_rel_test = X_mask_test[:, reliability_indices]


# ============================================================
# 5. DATASET CLASS
# ============================================================

class FusionDataset(Dataset):

    def __init__(
        self,
        image,
        mask,
        reliability,
        labels
    ):
        self.image = torch.tensor(
            image, dtype=torch.float32
        )

        self.mask = torch.tensor(
            mask, dtype=torch.float32
        )

        self.reliability = torch.tensor(
            reliability, dtype=torch.float32
        )

        self.labels = torch.tensor(
            labels, dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.image[idx],
            self.mask[idx],
            self.reliability[idx],
            self.labels[idx]
        )


train_dataset = FusionDataset(
    X_img_train,
    X_mask_train,
    X_rel_train,
    y_train
)

val_dataset = FusionDataset(
    X_img_val,
    X_mask_val,
    X_rel_val,
    y_val
)

test_dataset = FusionDataset(
    X_img_test,
    X_mask_test,
    X_rel_test,
    y_test
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# 6. MODEL ARCHITECTURES
# ============================================================

class AblationModel(nn.Module):

    def __init__(self, variant, num_classes):

        super().__init__()

        self.variant = variant

        # Image feature branch: 512 -> 128
        self.image_branch = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        # Mask feature branch: 10 -> 128
        self.mask_branch = nn.Sequential(
            nn.Linear(10, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 128),
            nn.ReLU()
        )

        # Adaptive gate
        self.adaptive_gate = nn.Sequential(
            nn.Linear(10, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

        # Reliability-guided gate
        self.reliability_gate = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

        # IMPORTANT: A2 receives 512 + 10 = 522 features
        if variant == "A1_ImageOnly":
            classifier_input = 128

        elif variant == "A2_StandardFusion":
            classifier_input = 522

        elif variant in [
            "A3_AdditiveFusion",
            "A4_AdaptiveFusion",
            "A5_ReliabilityGuidedFusion"
        ]:
            classifier_input = 128

        else:
            raise ValueError(
                f"Unknown model variant: {variant}"
            )

        self.classifier = nn.Sequential(
            nn.Linear(classifier_input, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(
        self,
        image,
        mask,
        reliability
    ):

        image_features = self.image_branch(image)
        mask_features = self.mask_branch(mask)

        # A1: Image-only
        if self.variant == "A1_ImageOnly":

            fused = image_features

        # A2: Direct concatenation
        elif self.variant == "A2_StandardFusion":

            fused = torch.cat(
                [image, mask],
                dim=1
            )

        # A3: Additive fusion without gating
        elif self.variant == "A3_AdditiveFusion":

            fused = (
                image_features + mask_features
            )

        # A4: Adaptive gated fusion
        elif self.variant == "A4_AdaptiveFusion":

            gate = self.adaptive_gate(mask)

            fused = (
                image_features +
                gate * mask_features
            )

        # A5: Reliability-guided gated fusion
        elif self.variant == "A5_ReliabilityGuidedFusion":

            gate = self.reliability_gate(reliability)

            fused = (
                image_features +
                gate * mask_features
            )

        else:
            raise ValueError(
                "Unknown model variant"
            )

        return self.classifier(fused)


# ============================================================
# 7. CLASS WEIGHTS
# ============================================================

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(num_classes),
    y=y_train
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(DEVICE)


# ============================================================
# 8. EVALUATION FUNCTION
# ============================================================

def evaluate(model, loader, criterion):

    model.eval()

    all_labels = []
    all_predictions = []

    total_loss = 0.0

    with torch.no_grad():

        for image, mask, reliability, labels in loader:

            image = image.to(DEVICE)
            mask = mask.to(DEVICE)
            reliability = reliability.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(
                image,
                mask,
                reliability
            )

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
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

    average_loss = total_loss / len(loader)

    return (
        average_loss,
        accuracy,
        macro_f1,
        weighted_f1
    )


# ============================================================
# 9. TRAINING FUNCTION
# ============================================================

def train_variant(variant):

    print("\n" + "=" * 65)
    print("Starting:", variant)
    print("=" * 65)

    model = AblationModel(
        variant,
        num_classes
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    best_val_f1 = -1.0
    best_epoch = 0
    patience_counter = 0
    best_state = None

    for epoch in range(1, EPOCHS + 1):

        model.train()

        running_loss = 0.0

        for image, mask, reliability, labels in train_loader:

            image = image.to(DEVICE)
            mask = mask.to(DEVICE)
            reliability = reliability.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(
                image,
                mask,
                reliability
            )

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = (
            running_loss / len(train_loader)
        )

        (
            val_loss,
            val_acc,
            val_f1,
            val_weighted_f1
        ) = evaluate(
            model,
            val_loader,
            criterion
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"Val Macro-F1: {val_f1:.4f}"
        )

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1
            best_epoch = epoch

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
            f"Training failed for {variant}"
        )

    # Restore best validation checkpoint
    model.load_state_dict(best_state)

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"{variant}.pth"
    )

    torch.save(
        {
            "model_state_dict": best_state,
            "variant": variant,
            "classes": classes,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_f1
        },
        checkpoint_path
    )

    # Evaluate test set after model selection
    (
        test_loss,
        test_acc,
        test_f1,
        test_weighted_f1
    ) = evaluate(
        model,
        test_loader,
        criterion
    )

    print("\nTest Results:", variant)
    print("Best Epoch:", best_epoch)
    print("Validation Macro-F1:", round(best_val_f1, 4))
    print("Test Accuracy:", round(test_acc, 4))
    print("Test Macro-F1:", round(test_f1, 4))
    print("Test Weighted-F1:", round(test_weighted_f1, 4))

    return {
        "Model": variant,
        "Best_Epoch": best_epoch,
        "Best_Validation_Macro_F1": best_val_f1,
        "Test_Loss": test_loss,
        "Test_Accuracy": test_acc,
        "Test_Macro_F1": test_f1,
        "Test_Weighted_F1": test_weighted_f1
    }


# ============================================================
# 10. RUN ALL FIVE EXPERIMENTS
# ============================================================

variants = [
    "A1_ImageOnly",
    "A2_StandardFusion",
    "A3_AdditiveFusion",
    "A4_AdaptiveFusion",
    "A5_ReliabilityGuidedFusion"
]

results = []

partial_results_path = os.path.join(
    OUTPUT_DIR,
    "ablation_results_partial.csv"
)

final_results_path = os.path.join(
    OUTPUT_DIR,
    "ablation_results.csv"
)

for variant in variants:

    result = train_variant(variant)

    results.append(result)

    # Save results after each completed model
    pd.DataFrame(results).to_csv(
        partial_results_path,
        index=False
    )

    print(
        "\nProgress:",
        len(results),
        "of",
        len(variants),
        "models completed."
    )


# ============================================================
# 11. SAVE FINAL COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Test_Macro_F1",
    ascending=False
)

results_df.to_csv(
    final_results_path,
    index=False
)

print("\n" + "=" * 65)
print("ABLATION STUDY COMPLETED")
print("=" * 65)

print(
    results_df.to_string(index=False)
)

print("\nFinal results:", final_results_path)
print("Partial results:", partial_results_path)
print("Checkpoints:", CHECKPOINT_DIR)
