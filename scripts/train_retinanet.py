
from pathlib import Path
import csv
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn

from PIL import Image, ImageDraw
from torch.utils.data import Dataset, DataLoader

from torchvision.models.detection import (
    retinanet_resnet50_fpn,
    RetinaNet_ResNet50_FPN_Weights
)
from torchvision.transforms.functional import to_tensor
from torchvision.ops import box_iou


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
IMAGE_SIZE = 320
BATCH_SIZE = 1
EPOCHS = 3

LEARNING_RATE = 0.00005
WEIGHT_DECAY = 0.0005

DEVICE = torch.device("cpu")

CSV_PATH = Path("outputs/detection/detection_annotations.csv")

OUTPUT_DIR = Path("outputs/detection")
CHECKPOINT_DIR = Path("checkpoints/detection")
VIS_DIR = OUTPUT_DIR / "improved_visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("=" * 60)
print("IMPROVED RETINANET TRAINING")
print("=" * 60)

print("Device:", DEVICE)
print("Image size:", IMAGE_SIZE)
print("Epochs:", EPOCHS)


# ============================================================
# 2. DATASET
# ============================================================

class LesionDataset(Dataset):

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        image = Image.open(
            row["image_path"]
        ).convert("RGB")

        original_width, original_height = image.size

        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR
        )

        sx = IMAGE_SIZE / original_width
        sy = IMAGE_SIZE / original_height

        x1 = float(row["x_min"]) * sx
        y1 = float(row["y_min"]) * sy
        x2 = float(row["x_max"]) * sx
        y2 = float(row["y_max"]) * sy

        x1 = max(0, min(x1, IMAGE_SIZE - 1))
        y1 = max(0, min(y1, IMAGE_SIZE - 1))
        x2 = max(x1 + 1, min(x2, IMAGE_SIZE))
        y2 = max(y1 + 1, min(y2, IMAGE_SIZE))

        boxes = torch.tensor(
            [[x1, y1, x2, y2]],
            dtype=torch.float32
        )

        target = {
            "boxes": boxes,
            "labels": torch.tensor(
                [1], dtype=torch.int64
            ),
            "image_id": torch.tensor(
                index, dtype=torch.int64
            ),
            "area": torch.tensor(
                [(x2 - x1) * (y2 - y1)],
                dtype=torch.float32
            ),
            "iscrowd": torch.tensor(
                [0], dtype=torch.int64
            )
        }

        return to_tensor(image), target


def collate_fn(batch):
    return tuple(zip(*batch))


# ============================================================
# 3. LOAD DATA
# ============================================================

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Annotation CSV not found: {CSV_PATH}"
    )

with open(CSV_PATH, "r") as f:
    rows = list(csv.DictReader(f))

required_columns = [
    "image_path",
    "x_min",
    "y_min",
    "x_max",
    "y_max"
]

for column in required_columns:
    if column not in rows[0]:
        raise ValueError(
            f"Missing CSV column: {column}"
        )

# Verify image paths
valid_rows = []

for row in rows:
    if Path(row["image_path"]).exists():
        valid_rows.append(row)

rows = valid_rows

if len(rows) < 10:
    raise ValueError("Insufficient valid images.")

random.shuffle(rows)

n = len(rows)

train_end = int(0.70 * n)
val_end = int(0.85 * n)

train_rows = rows[:train_end]
val_rows = rows[train_end:val_end]
test_rows = rows[val_end:]

print("\nDATA SPLIT")
print("Training:", len(train_rows))
print("Validation:", len(val_rows))
print("Testing:", len(test_rows))


# Save split manifests
for name, split_rows in [
    ("train", train_rows),
    ("validation", val_rows),
    ("test", test_rows)
]:

    split_path = OUTPUT_DIR / f"retinanet_{name}_split.csv"

    with open(split_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(split_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(split_rows)


# ============================================================
# 4. DATA LOADERS
# ============================================================

train_dataset = LesionDataset(train_rows)
val_dataset = LesionDataset(val_rows)
test_dataset = LesionDataset(test_rows)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    collate_fn=collate_fn
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_fn
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_fn
)


# ============================================================
# 5. COCO-PRETRAINED RETINANET
# ============================================================

print("\nLoading COCO-pretrained RetinaNet...")

weights = RetinaNet_ResNet50_FPN_Weights.DEFAULT

model = retinanet_resnet50_fpn(
    weights=weights,
    min_size=IMAGE_SIZE,
    max_size=IMAGE_SIZE
)

old_head = model.head.classification_head
old_conv = old_head.cls_logits

anchors = old_head.num_anchors
old_classes = old_head.num_classes

print("Original classes:", old_classes)
print("Anchors per location:", anchors)

# New classification head:
# Class 0 = background
# Class 1 = lesion

new_conv = nn.Conv2d(
    in_channels=old_conv.in_channels,
    out_channels=anchors * 2,
    kernel_size=3,
    stride=1,
    padding=1
)

# Initialize from pretrained COCO classifier channels.
# This is transfer initialization, not lesion-specific training.

with torch.no_grad():

    old_weights = old_conv.weight.view(
        anchors,
        old_classes,
        old_conv.in_channels,
        3,
        3
    )

    old_bias = old_conv.bias.view(
        anchors,
        old_classes
    )

    new_weights = new_conv.weight.view(
        anchors,
        2,
        new_conv.in_channels,
        3,
        3
    )

    new_bias = new_conv.bias.view(
        anchors,
        2
    )

    new_weights[:, 0].copy_(old_weights[:, 0])
    new_bias[:, 0].copy_(old_bias[:, 0])

    new_weights[:, 1].copy_(old_weights[:, 1])
    new_bias[:, 1].copy_(old_bias[:, 1])

model.head.classification_head.cls_logits = new_conv

# Critical fix: update class count
model.head.classification_head.num_classes = 2

model.to(DEVICE)

print("Classification head replaced.")
print("Number of classes:",
      model.head.classification_head.num_classes)

print("Output channels:",
      model.head.classification_head.cls_logits.out_channels)

assert model.head.classification_head.num_classes == 2
assert model.head.classification_head.cls_logits.out_channels == 18

print("RetinaNet model ready.")


# ============================================================
# 6. OPTIMIZER AND SCHEDULER
# ============================================================

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=LEARNING_RATE,
    momentum=0.9,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=4,
    gamma=0.5
)


# ============================================================
# 7. VALIDATION LOSS
# ============================================================

def calculate_validation_loss(model, loader):

    # RetinaNet returns losses in training mode.
    # Save and restore model state.

    was_training = model.training
    model.train()

    total_loss = 0.0
    count = 0

    with torch.no_grad():

        for images, targets in loader:

            images = [
                image.to(DEVICE)
                for image in images
            ]

            targets = [
                {
                    key: value.to(DEVICE)
                    for key, value in target.items()
                }
                for target in targets
            ]

            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

            if torch.isfinite(loss):
                total_loss += loss.item()
                count += 1

    model.train(was_training)

    return total_loss / max(count, 1)


# ============================================================
# 8. TRAINING LOOP
# ============================================================

best_val_loss = float("inf")
history = []

print("\nSTARTING TRAINING")

for epoch in range(EPOCHS):

    model.train()

    epoch_start = time.time()

    total_train_loss = 0.0
    total_batches = 0

    for step, (images, targets) in enumerate(train_loader):

        images = [
            image.to(DEVICE)
            for image in images
        ]

        targets = [
            {
                key: value.to(DEVICE)
                for key, value in target.items()
            }
            for target in targets
        ]

        optimizer.zero_grad(set_to_none=True)

        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss at epoch {epoch + 1}, step {step + 1}"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        total_train_loss += loss.item()
        total_batches += 1

        if (step + 1) % 100 == 0:

            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Step {step + 1}/{len(train_loader)} | "
                f"Loss: {loss.item():.5f}"
            )

    train_loss = (
        total_train_loss / max(total_batches, 1)
    )

    val_loss = calculate_validation_loss(
        model,
        val_loader
    )

    scheduler.step()

    epoch_time = time.time() - epoch_start

    record = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "validation_loss": val_loss,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "runtime_seconds": epoch_time
    }

    history.append(record)

    print("\nEPOCH SUMMARY")
    print("Epoch:", epoch + 1)
    print("Training loss:", round(train_loss, 5))
    print("Validation loss:", round(val_loss, 5))
    print("Runtime:", round(epoch_time, 2), "seconds")

    with open(
        OUTPUT_DIR / "improved_retinanet_history.json",
        "w"
    ) as f:
        json.dump(history, f, indent=4)

    # Save best validation checkpoint
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "image_size": IMAGE_SIZE,
                "seed": SEED,
                "epochs_completed": epoch + 1,
                "best_validation_loss": best_val_loss
            },
            CHECKPOINT_DIR / "improved_retinanet.pth"
        )

        print("Best checkpoint saved.")

    print("-" * 60)


# ============================================================
# 9. LOAD BEST MODEL
# ============================================================

checkpoint_path = (
    CHECKPOINT_DIR / "improved_retinanet.pth"
)

if not checkpoint_path.exists():
    raise FileNotFoundError(
        "Best RetinaNet checkpoint was not created."
    )

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

model.score_thresh = 0.05
model.detections_per_img = 100

print("\nBest epoch:",
      checkpoint["epochs_completed"])

print("Best validation loss:",
      checkpoint["best_validation_loss"])


# ============================================================
# 10. SIMPLIFIED AP@0.5 EVALUATION
# ============================================================

def evaluate_detector(model, loader):

    scores_all = []
    matches_all = []

    total_gt = 0

    model.eval()

    with torch.no_grad():

        for images, targets in loader:

            images = [
                image.to(DEVICE)
                for image in images
            ]

            predictions = model(images)

            for prediction, target in zip(
                predictions,
                targets
            ):

                pred_boxes = prediction["boxes"].cpu()
                pred_scores = prediction["scores"].cpu()

                gt_boxes = target["boxes"].cpu()

                total_gt += len(gt_boxes)

                if len(pred_boxes) == 0:
                    continue

                order = torch.argsort(
                    pred_scores,
                    descending=True
                )

                pred_boxes = pred_boxes[order]
                pred_scores = pred_scores[order]

                ious = box_iou(
                    pred_boxes,
                    gt_boxes
                )

                matched_gt = set()

                for i in range(len(pred_boxes)):

                    best_iou, best_index = ious[i].max(0)

                    gt_index = int(best_index)

                    matched = (
                        best_iou.item() >= 0.5
                        and gt_index not in matched_gt
                    )

                    if matched:
                        matched_gt.add(gt_index)

                    scores_all.append(
                        pred_scores[i].item()
                    )

                    matches_all.append(
                        int(matched)
                    )

    if len(scores_all) == 0:

        return {
            "precision": 0.0,
            "recall": 0.0,
            "ap50_simplified": 0.0,
            "ground_truth_boxes": total_gt,
            "predictions": 0
        }

    order = np.argsort(
        -np.array(scores_all)
    )

    matches = np.array(
        matches_all
    )[order]

    tp = np.cumsum(matches)
    fp = np.cumsum(1 - matches)

    precision_curve = (
        tp / np.maximum(tp + fp, 1)
    )

    recall_curve = (
        tp / max(total_gt, 1)
    )

    recall_levels = np.linspace(
        0,
        1,
        101
    )

    interpolated_precision = []

    for recall_level in recall_levels:

        valid_precision = precision_curve[
            recall_curve >= recall_level
        ]

        if len(valid_precision):
            interpolated_precision.append(
                valid_precision.max()
            )
        else:
            interpolated_precision.append(0.0)

    ap50 = float(
        np.mean(interpolated_precision)
    )

    return {
        "precision": float(precision_curve[-1]),
        "recall": float(recall_curve[-1]),
        "ap50_simplified": ap50,
        "ground_truth_boxes": total_gt,
        "predictions": len(scores_all)
    }


# ============================================================
# 11. TEST EVALUATION
# ============================================================

print("\nEVALUATING TEST DATA")

test_results = evaluate_detector(
    model,
    test_loader
)

print("\nRETINANET TEST RESULTS")

for key, value in test_results.items():
    print(key, ":", value)

with open(
    OUTPUT_DIR / "improved_retinanet_test_results.json",
    "w"
) as f:
    json.dump(test_results, f, indent=4)


# ============================================================
# 12. VISUALIZATION
# ============================================================

print("\nGENERATING VISUALIZATIONS")

model.eval()

with torch.no_grad():

    for index in range(
        min(20, len(test_dataset))
    ):

        image_tensor, target = test_dataset[index]

        prediction = model([
            image_tensor.to(DEVICE)
        ])[0]

        image = Image.open(
            test_rows[index]["image_path"]
        ).convert("RGB")

        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        draw = ImageDraw.Draw(image)

        # Ground truth: GREEN
        for box in target["boxes"]:

            draw.rectangle(
                box.tolist(),
                outline="green",
                width=3
            )

        # Predictions: RED
        for box, score in zip(
            prediction["boxes"].cpu(),
            prediction["scores"].cpu()
        ):

            if score.item() < 0.05:
                continue

            draw.rectangle(
                box.tolist(),
                outline="red",
                width=2
            )

            draw.text(
                (
                    int(box[0]),
                    int(box[1])
                ),
                f"{score.item():.3f}",
                fill="red"
            )

        image.save(
            VIS_DIR / f"improved_detection_{index}.jpg"
        )


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("RETINANET EXPERIMENT COMPLETED")
print("=" * 60)

print(
    "Checkpoint:",
    CHECKPOINT_DIR / "improved_retinanet.pth"
)

print(
    "Training history:",
    OUTPUT_DIR / "improved_retinanet_history.json"
)

print(
    "Test results:",
    OUTPUT_DIR / "improved_retinanet_test_results.json"
)

print(
    "Visualizations:",
    VIS_DIR
)

print("\nBest validation loss:", best_val_loss)
print("Test AP@0.5 (simplified):",
      test_results["ap50_simplified"])
