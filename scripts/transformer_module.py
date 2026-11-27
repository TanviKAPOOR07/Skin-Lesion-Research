
import os
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# --------------------------------------------------
# 1. REPRODUCIBILITY AND CONFIGURATION
# --------------------------------------------------

SEED = 42
EPOCHS = 8
BATCH_SIZE = 64
LEARNING_RATE = 0.0005
PATIENCE = 3

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")

os.makedirs("outputs/transformer", exist_ok=True)
os.makedirs("checkpoints/transformer", exist_ok=True)

print("=" * 60)
print("TRANSFORMER MODULE - SKIN LESION FEATURE ANALYSIS")
print("=" * 60)

# --------------------------------------------------
# 2. LOAD EXISTING FEATURE DATA
# --------------------------------------------------

print("\n1. LOADING FEATURE DATA")

base_path = "outputs/fusion"

train_df = pd.read_csv(
    f"{base_path}/train_features.csv"
)

val_df = pd.read_csv(
    f"{base_path}/validation_features.csv"
)

test_df = pd.read_csv(
    f"{base_path}/test_features.csv"
)

image_cols = [
    f"img_feature_{i}" for i in range(512)
]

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

required_cols = image_cols + mask_cols + ["label"]

for name, df in [
    ("train", train_df),
    ("validation", val_df),
    ("test", test_df)
]:
    missing = set(required_cols) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {name}: {sorted(missing)}"
        )

print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))
print("Test samples:", len(test_df))

# --------------------------------------------------
# 3. PREPROCESSING
# Fit scalers ONLY on training data
# --------------------------------------------------

print("\n2. PREPROCESSING")

image_scaler = StandardScaler()
mask_scaler = StandardScaler()

X_train_img = image_scaler.fit_transform(
    train_df[image_cols].values
)

X_val_img = image_scaler.transform(
    val_df[image_cols].values
)

X_test_img = image_scaler.transform(
    test_df[image_cols].values
)

X_train_mask = mask_scaler.fit_transform(
    train_df[mask_cols].values
)

X_val_mask = mask_scaler.transform(
    val_df[mask_cols].values
)

X_test_mask = mask_scaler.transform(
    test_df[mask_cols].values
)

label_encoder = LabelEncoder()

y_train = label_encoder.fit_transform(
    train_df["label"].astype(str)
)

y_val = label_encoder.transform(
    val_df["label"].astype(str)
)

y_test = label_encoder.transform(
    test_df["label"].astype(str)
)

NUM_CLASSES = len(label_encoder.classes_)

print("Image features:", X_train_img.shape[1])
print("Morphology features:", X_train_mask.shape[1])
print("Classes:", list(label_encoder.classes_))

# --------------------------------------------------
# 4. DATASET
# 512 image features -> 8 tokens of 64 features
# Morphology features -> one additional token
# --------------------------------------------------

class LesionFeatureDataset(Dataset):

    def __init__(self, image_features, mask_features, labels):

        self.images = torch.tensor(
            image_features,
            dtype=torch.float32
        )

        self.masks = torch.tensor(
            mask_features,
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


train_dataset = LesionFeatureDataset(
    X_train_img, X_train_mask, y_train
)

val_dataset = LesionFeatureDataset(
    X_val_img, X_val_mask, y_val
)

test_dataset = LesionFeatureDataset(
    X_test_img, X_test_mask, y_test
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

# --------------------------------------------------
# 5. TRANSFORMER ENCODER
# --------------------------------------------------

print("\n3. BUILDING TRANSFORMER ENCODER")


class TransformerBlock(nn.Module):

    def __init__(self, dimension=64, heads=4):

        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=dimension,
            num_heads=heads,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(dimension)
        self.norm2 = nn.LayerNorm(dimension)

        self.feed_forward = nn.Sequential(
            nn.Linear(dimension, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, dimension)
        )

        self.dropout = nn.Dropout(0.1)

    def forward(self, x):

        attention_output, attention_weights = self.attention(
            x,
            x,
            x,
            need_weights=True,
            average_attn_weights=False
        )

        x = self.norm1(
            x + self.dropout(attention_output)
        )

        ff_output = self.feed_forward(x)

        x = self.norm2(
            x + self.dropout(ff_output)
        )

        return x, attention_weights


class LesionTransformer(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.image_projection = nn.Linear(64, 64)

        self.mask_projection = nn.Linear(10, 64)

        self.cls_token = nn.Parameter(
            torch.randn(1, 1, 64) * 0.02
        )

        # 1 CLS token + 8 image tokens + 1 morphology token
        self.position_embedding = nn.Parameter(
            torch.randn(1, 10, 64) * 0.02
        )

        self.encoder = TransformerBlock(
            dimension=64,
            heads=4
        )

        self.classifier = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, image_features, mask_features):

        batch_size = image_features.shape[0]

        # Convert 512 features into 8 tokens
        image_tokens = image_features.reshape(
            batch_size, 8, 64
        )

        image_tokens = self.image_projection(
            image_tokens
        )

        # Create one morphology token
        mask_token = self.mask_projection(
            mask_features
        ).unsqueeze(1)

        # CLS token
        cls = self.cls_token.expand(
            batch_size, -1, -1
        )

        # Combine all tokens
        tokens = torch.cat(
            [cls, image_tokens, mask_token],
            dim=1
        )

        tokens = tokens + self.position_embedding

        encoded, attention_weights = self.encoder(tokens)

        cls_output = encoded[:, 0, :]

        logits = self.classifier(cls_output)

        return logits, attention_weights


model = LesionTransformer(
    num_classes=NUM_CLASSES
).to(DEVICE)

print(model)

# --------------------------------------------------
# 6. LOSS, OPTIMIZER AND CLASS WEIGHTS
# --------------------------------------------------

class_counts = np.bincount(
    y_train,
    minlength=NUM_CLASSES
)

class_weights = len(y_train) / (
    NUM_CLASSES * np.maximum(class_counts, 1)
)

criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(
        class_weights,
        dtype=torch.float32
    )
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)

# --------------------------------------------------
# 7. VALIDATION FUNCTION
# --------------------------------------------------

def evaluate(loader):

    model.eval()

    all_predictions = []
    all_labels = []
    total_loss = 0

    with torch.no_grad():

        for images, masks, labels in loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            labels = labels.to(DEVICE)

            logits, _ = model(images, masks)

            loss = criterion(logits, labels)

            total_loss += loss.item() * len(labels)

            predictions = torch.argmax(
                logits, dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    accuracy = accuracy_score(
        all_labels, all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    average_loss = total_loss / len(loader.dataset)

    return average_loss, accuracy, macro_f1


# --------------------------------------------------
# 8. TRAIN TRANSFORMER
# --------------------------------------------------

print("\n4. TRAINING TRANSFORMER")

best_val_f1 = -1
best_epoch = 0
patience_counter = 0

history = []

checkpoint_path = (
    "checkpoints/transformer/best_transformer.pth"
)

for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0

    for images, masks, labels in train_loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        logits, _ = model(images, masks)

        loss = criterion(logits, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )

        optimizer.step()

        total_train_loss += (
            loss.item() * len(labels)
        )

    train_loss = (
        total_train_loss / len(train_dataset)
    )

    val_loss, val_accuracy, val_f1 = evaluate(
        val_loader
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "validation_loss": val_loss,
        "validation_accuracy": val_accuracy,
        "validation_macro_f1": val_f1
    })

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.4f} | "
        f"Val Macro-F1: {val_f1:.4f}"
    )

    if val_f1 > best_val_f1:

        best_val_f1 = val_f1
        best_epoch = epoch + 1
        patience_counter = 0

        torch.save(
            model.state_dict(),
            checkpoint_path
        )

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("Early stopping activated.")
        break


# --------------------------------------------------
# 9. SAVE TRAINING HISTORY
# --------------------------------------------------

history_df = pd.DataFrame(history)

history_df.to_csv(
    "outputs/transformer/training_history.csv",
    index=False
)

# Load best validation checkpoint
model.load_state_dict(
    torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )
)

print("\nBest validation epoch:", best_epoch)
print("Best validation Macro-F1:", best_val_f1)

# --------------------------------------------------
# 10. FINAL TEST EVALUATION
# --------------------------------------------------

print("\n5. FINAL TEST EVALUATION")

test_loss, test_accuracy, test_macro_f1 = evaluate(
    test_loader
)

model.eval()

all_predictions = []
all_labels = []
attention_matrices = []

with torch.no_grad():

    for images, masks, labels in test_loader:

        logits, attention = model(
            images.to(DEVICE),
            masks.to(DEVICE)
        )

        predictions = torch.argmax(
            logits, dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )

        attention_matrices.append(
            attention.cpu().numpy()
        )

print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy, 4))
print("Test Macro-F1:", round(test_macro_f1, 4))

print("\nClassification Report:")

report = classification_report(
    all_labels,
    all_predictions,
    labels=np.arange(NUM_CLASSES),
    target_names=label_encoder.classes_,
    zero_division=0
)

print(report)

with open(
    "outputs/transformer/classification_report.txt",
    "w"
) as file:

    file.write(report)

# --------------------------------------------------
# 11. SAVE TEST METRICS
# --------------------------------------------------

metrics = {
    "best_epoch": int(best_epoch),
    "best_validation_macro_f1": float(best_val_f1),
    "test_loss": float(test_loss),
    "test_accuracy": float(test_accuracy),
    "test_macro_f1": float(test_macro_f1),
    "classes": label_encoder.classes_.tolist()
}

with open(
    "outputs/transformer/test_metrics.json",
    "w"
) as file:

    json.dump(metrics, file, indent=4)

# --------------------------------------------------
# 12. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=np.arange(NUM_CLASSES)
)

plt.figure(figsize=(8, 6))

plt.imshow(cm, interpolation="nearest")
plt.title("Transformer Confusion Matrix")
plt.colorbar()

plt.xticks(
    np.arange(NUM_CLASSES),
    label_encoder.classes_,
    rotation=45
)

plt.yticks(
    np.arange(NUM_CLASSES),
    label_encoder.classes_
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        plt.text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    "outputs/transformer/confusion_matrix.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 13. ATTENTION VISUALIZATION
# --------------------------------------------------

print("\n6. GENERATING ATTENTION VISUALIZATION")

attention_array = np.concatenate(
    attention_matrices,
    axis=0
)

# Average across test samples and attention heads
mean_attention = attention_array.mean(axis=(0, 1))

# CLS token attention to 8 image tokens and 1 morphology token
cls_attention = mean_attention[0, 1:]

token_names = [
    f"Image token {i + 1}" for i in range(8)
] + ["Morphology"]

plt.figure(figsize=(10, 5))

plt.bar(
    token_names,
    cls_attention
)

plt.title("Transformer CLS Attention Summary")
plt.xlabel("Feature Tokens")
plt.ylabel("Mean Attention Weight")
plt.xticks(rotation=35)

plt.tight_layout()

plt.savefig(
    "outputs/transformer/attention_summary.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 14. SAVE MODEL CONFIGURATION
# --------------------------------------------------

config = {
    "image_features": 512,
    "image_tokens": 8,
    "morphology_features": 10,
    "morphology_tokens": 1,
    "embedding_dimension": 64,
    "attention_heads": 4,
    "transformer_blocks": 1,
    "number_of_classes": NUM_CLASSES,
    "classes": label_encoder.classes_.tolist(),
    "seed": SEED
}

with open(
    "outputs/transformer/model_config.json",
    "w"
) as file:

    json.dump(config, file, indent=4)

print("\nSaved files:")
print(checkpoint_path)
print("outputs/transformer/training_history.csv")
print("outputs/transformer/test_metrics.json")
print("outputs/transformer/classification_report.txt")
print("outputs/transformer/confusion_matrix.png")
print("outputs/transformer/attention_summary.png")
print("outputs/transformer/model_config.json")

print("\n" + "=" * 60)
print("TRANSFORMER MODULE COMPLETED")
print("=" * 60)
