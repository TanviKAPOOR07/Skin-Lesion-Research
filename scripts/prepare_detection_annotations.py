
from pathlib import Path
import csv
import numpy as np
from PIL import Image, ImageDraw

IMAGE_DIR = Path(
    "/Users/tanvikapoor/Desktop/ISIC-2017_Training_Data 2"
)

MASK_DIR = Path(
    "/Users/tanvikapoor/Desktop/ISIC-2017_Training_Part1_GroundTruth"
)

OUTPUT_DIR = Path("outputs/detection")
VIS_DIR = OUTPUT_DIR / "visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

rows = []
missing_masks = []
empty_masks = []

image_paths = sorted(IMAGE_DIR.glob("*.jpg"))

for image_path in image_paths:

    image_id = image_path.stem
    mask_path = MASK_DIR / f"{image_id}_segmentation.png"

    if not mask_path.exists():
        missing_masks.append(image_id)
        continue

    mask = np.array(
        Image.open(mask_path).convert("L")
    )

    binary = mask > 127

    ys, xs = np.where(binary)

    if len(xs) == 0:
        empty_masks.append(image_id)
        continue

    x_min = int(xs.min())
    y_min = int(ys.min())
    x_max = int(xs.max())
    y_max = int(ys.max())

    rows.append({
        "image_id": image_id,
        "image_path": str(image_path),
        "mask_path": str(mask_path),
        "x_min": x_min,
        "y_min": y_min,
        "x_max": x_max,
        "y_max": y_max
    })

    # Save visual verification for first 20 images
    if len(rows) <= 20:
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)

        draw.rectangle(
            [x_min, y_min, x_max, y_max],
            outline="red",
            width=4
        )

        image.save(
            VIS_DIR / f"{image_id}_bbox.jpg"
        )

csv_path = OUTPUT_DIR / "detection_annotations.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "image_id",
            "image_path",
            "mask_path",
            "x_min",
            "y_min",
            "x_max",
            "y_max"
        ]
    )
    writer.writeheader()
    writer.writerows(rows)

print("\nDETECTION ANNOTATION SUMMARY")
print("----------------------------")
print("Images found:", len(image_paths))
print("Valid bounding boxes:", len(rows))
print("Missing masks:", len(missing_masks))
print("Empty masks:", len(empty_masks))
print("CSV saved:", csv_path)
print("Visualizations:", VIS_DIR)
