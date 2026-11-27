
from pathlib import Path
import csv
import random

import torch
import numpy as np

from PIL import Image, ImageDraw
from torchvision.models.detection import retinanet_resnet50_fpn
from torchvision.ops import box_iou
from torchvision.transforms.functional import to_tensor


# ==========================================
# CONFIGURATION
# ==========================================

SEED = 42
IMAGE_SIZE = 320
DEVICE = torch.device("cpu")

CSV_PATH = Path("outputs/detection/detection_annotations.csv")
CHECKPOINT_PATH = Path("checkpoints/detection/best_retinanet.pth")
OUTPUT_DIR = Path("outputs/detection/diagnostics")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
torch.manual_seed(SEED)

print("Device:", DEVICE)


# ==========================================
# LOAD DATA
# ==========================================

with open(CSV_PATH, "r") as file:
    rows = list(csv.DictReader(file))

random.shuffle(rows)

n = len(rows)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

test_rows = rows[val_end:]

print("Test images available:", len(test_rows))


# ==========================================
# LOAD RETINANET
# ==========================================

print("\nLoading RetinaNet...")

model = retinanet_resnet50_fpn(
    weights=None,
    weights_backbone=None,
    num_classes=2,
    min_size=IMAGE_SIZE,
    max_size=IMAGE_SIZE
)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE
)

model.load_state_dict(checkpoint["model_state_dict"])

# Diagnostic settings:
# Allow low-confidence predictions to be returned.
model.score_thresh = 0.0
model.detections_per_img = 20

model.to(DEVICE)
model.eval()

print("RetinaNet checkpoint loaded successfully.")


# ==========================================
# DIAGNOSTIC EVALUATION
# ==========================================

all_scores = []
all_best_ious = []
all_prediction_counts = []

diagnostic_rows = []

with torch.no_grad():

    for index, row in enumerate(test_rows[:60]):

        image_path = row["image_path"]

        image = Image.open(image_path).convert("RGB")

        original_width, original_height = image.size

        resized = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR
        )

        sx = IMAGE_SIZE / original_width
        sy = IMAGE_SIZE / original_height

        gt_box = torch.tensor(
            [[
                float(row["x_min"]) * sx,
                float(row["y_min"]) * sy,
                float(row["x_max"]) * sx,
                float(row["y_max"]) * sy
            ]],
            dtype=torch.float32
        )

        image_tensor = to_tensor(resized).to(DEVICE)

        prediction = model([image_tensor])[0]

        pred_boxes = prediction["boxes"].cpu()
        scores = prediction["scores"].cpu()

        prediction_count = len(scores)

        all_prediction_counts.append(prediction_count)

        if prediction_count > 0:

            top_score = scores.max().item()
            all_scores.append(top_score)

            ious = box_iou(pred_boxes, gt_box)

            best_iou = ious.max().item()
            all_best_ious.append(best_iou)

        else:
            top_score = 0.0
            best_iou = 0.0

        print(
            f"{row['image_id']} | "
            f"Top confidence: {top_score:.8f} | "
            f"Predictions: {prediction_count} | "
            f"Best IoU: {best_iou:.4f}"
        )

        # ======================================
        # VISUALIZATION
        # ======================================

        draw = ImageDraw.Draw(resized)

        # Ground truth: GREEN
        gt = gt_box[0].tolist()

        draw.rectangle(
            gt,
            outline="green",
            width=3
        )

        draw.text(
            (int(gt[0]), int(gt[1])),
            "Ground Truth",
            fill="green"
        )

        # Predictions: RED
        for box, score in zip(pred_boxes, scores):

            box = box.tolist()

            draw.rectangle(
                box,
                outline="red",
                width=2
            )

            draw.text(
                (int(box[0]), int(box[1])),
                f"Score: {score.item():.5f}",
                fill="red"
            )

        output_path = OUTPUT_DIR / f"diagnostic_{index}.jpg"

        resized.save(output_path)

        diagnostic_rows.append({
            "image_id": row["image_id"],
            "prediction_count": prediction_count,
            "top_confidence": top_score,
            "best_iou": best_iou
        })


# ==========================================
# SUMMARY
# ==========================================

print("\n" + "=" * 45)
print("RETINANET DIAGNOSTIC SUMMARY")
print("=" * 45)

print("Images inspected:", len(diagnostic_rows))

print(
    "Images with predictions:",
    sum(c > 0 for c in all_prediction_counts)
)

print(
    "Mean predictions per image:",
    np.mean(all_prediction_counts)
)

if all_scores:

    print("Maximum confidence:", np.max(all_scores))
    print("Mean confidence:", np.mean(all_scores))
    print("Minimum confidence:", np.min(all_scores))

else:

    print("No predictions returned by the model.")

if all_best_ious:

    print("Mean best IoU:", np.mean(all_best_ious))

else:

    print("No IoU comparisons available.")


# ==========================================
# SAVE DIAGNOSTIC CSV
# ==========================================

csv_output = OUTPUT_DIR / "diagnostic_results.csv"

with open(csv_output, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "image_id",
            "prediction_count",
            "top_confidence",
            "best_iou"
        ]
    )

    writer.writeheader()
    writer.writerows(diagnostic_rows)


print("\nDiagnostic CSV:", csv_output)
print("Diagnostic images:", OUTPUT_DIR)
print("\nDiagnostic completed.")
