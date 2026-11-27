
import os
import glob
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import cv2

from PIL import Image
from torchvision import models, transforms


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = "/Users/tanvikapoor/Desktop/dataverse_files"

CLASSIFIER_CHECKPOINT = "checkpoints/best_resnet18.pth"
SEGMENTATION_CHECKPOINT = "checkpoints/best_enhanced_resnet_unet.pth"

OUTPUT_DIR = "outputs/fusion"

DEVICE = torch.device("cpu")

SPLIT_FILES = {
    "train": "outputs/train_metadata.csv",
    "validation": "outputs/val_metadata.csv",
    "test": "outputs/test_metadata.csv"
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.set_num_threads(2)

print("Device:", DEVICE)


# ============================================================
# 2. MODEL ARCHITECTURE COMPONENTS
# ============================================================

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class ASPP(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.branch1 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.branch2 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=2,
                dilation=2,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.branch3 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=4,
                dilation=4,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.branch4 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=6,
                dilation=6,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.project = nn.Sequential(
            nn.Conv2d(
                out_channels * 4,
                out_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        features = torch.cat([
            self.branch1(x),
            self.branch2(x),
            self.branch3(x),
            self.branch4(x)
        ], dim=1)

        return self.project(features)


class AttentionGate(nn.Module):

    def __init__(
        self,
        gate_channels,
        skip_channels,
        inter_channels
    ):
        super().__init__()

        self.gate_conv = nn.Sequential(
            nn.Conv2d(
                gate_channels,
                inter_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(inter_channels)
        )

        self.skip_conv = nn.Sequential(
            nn.Conv2d(
                skip_channels,
                inter_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(inter_channels)
        )

        self.attention = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate, skip):

        combined = self.relu(
            self.gate_conv(gate) +
            self.skip_conv(skip)
        )

        attention_map = self.attention(combined)

        return skip * attention_map


# ============================================================
# 3. ENHANCED RESNET18 U-NET
# ============================================================

class EnhancedResNetUNet(nn.Module):

    def __init__(self):
        super().__init__()

        backbone = models.resnet18(weights=None)

        self.initial = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu
        )

        self.pool = backbone.maxpool

        self.encoder1 = backbone.layer1
        self.encoder2 = backbone.layer2
        self.encoder3 = backbone.layer3
        self.encoder4 = backbone.layer4

        self.aspp = ASPP(512, 256)

        self.up4 = nn.ConvTranspose2d(
            256, 256, 2, stride=2
        )

        self.att4 = AttentionGate(256, 256, 128)
        self.dec4 = ConvBlock(512, 128)

        self.up3 = nn.ConvTranspose2d(
            128, 64, 2, stride=2
        )

        self.att3 = AttentionGate(64, 128, 64)
        self.dec3 = ConvBlock(192, 64)

        self.up2 = nn.ConvTranspose2d(
            64, 32, 2, stride=2
        )

        self.att2 = AttentionGate(32, 64, 32)
        self.dec2 = ConvBlock(96, 64)

        self.up1 = nn.ConvTranspose2d(
            64, 32, 2, stride=2
        )

        self.att1 = AttentionGate(32, 64, 32)
        self.dec1 = ConvBlock(96, 32)

        self.up0 = nn.ConvTranspose2d(
            32, 32, 2, stride=2
        )

        self.final_conv = nn.Conv2d(32, 1, 1)

    def forward(self, x):

        x0 = self.initial(x)

        x1 = self.encoder1(self.pool(x0))
        x2 = self.encoder2(x1)
        x3 = self.encoder3(x2)
        x4 = self.encoder4(x3)

        center = self.aspp(x4)

        d4 = self.up4(center)

        d4 = self.dec4(
            torch.cat([
                d4,
                self.att4(d4, x3)
            ], dim=1)
        )

        d3 = self.up3(d4)

        d3 = self.dec3(
            torch.cat([
                d3,
                self.att3(d3, x2)
            ], dim=1)
        )

        d2 = self.up2(d3)

        d2 = self.dec2(
            torch.cat([
                d2,
                self.att2(d2, x1)
            ], dim=1)
        )

        d1 = self.up1(d2)

        d1 = self.dec1(
            torch.cat([
                d1,
                self.att1(d1, x0)
            ], dim=1)
        )

        return self.final_conv(self.up0(d1))


# ============================================================
# 4. LOAD AND VERIFY HAM10000 SPLITS
# ============================================================

print("\nLoading HAM10000 image paths...")

image_map = {}

for folder in [
    "HAM10000_images_part_1",
    "HAM10000_images_part_2"
]:

    folder_path = os.path.join(ROOT, folder)

    paths = glob.glob(
        os.path.join(folder_path, "*.jpg")
    )

    for path in paths:

        image_id = os.path.splitext(
            os.path.basename(path)
        )[0]

        if image_id in image_map:
            raise ValueError(
                f"Duplicate image path found: {image_id}"
            )

        image_map[image_id] = path


print("Total image paths found:", len(image_map))

splits = {}

for split_name, csv_path in SPLIT_FILES.items():

    df = pd.read_csv(csv_path)

    required_columns = [
        "image_id",
        "lesion_id",
        "dx"
    ]

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(
                f"Missing column {column} in {csv_path}"
            )

    df["image_path"] = df["image_id"].map(image_map)

    missing = df["image_path"].isna().sum()

    if missing > 0:
        raise ValueError(
            f"{split_name}: {missing} image paths missing."
        )

    splits[split_name] = df.reset_index(drop=True)

    print(
        f"{split_name}: {len(df)} images loaded."
    )


# Verify no lesion leakage

for first, second in [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test")
]:

    overlap = (
        set(splits[first]["lesion_id"]) &
        set(splits[second]["lesion_id"])
    )

    if overlap:
        raise ValueError(
            f"Lesion leakage: {first} vs {second}"
        )

print("Lesion-level split verification passed.")


# ============================================================
# 5. IMAGE PREPROCESSING
# ============================================================

classifier_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


segmentation_transform = transforms.Compose([

    transforms.Resize((256, 256)),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ============================================================
# 6. LOAD CLASSIFICATION MODEL
# ============================================================

print("\nLoading ResNet18 classifier...")

classifier = models.resnet18(weights=None)

classifier.fc = nn.Linear(512, 7)

classifier_state = torch.load(
    CLASSIFIER_CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

classifier.load_state_dict(
    classifier_state,
    strict=True
)

classifier = classifier.to(DEVICE)
classifier.eval()

feature_extractor = nn.Sequential(
    *list(classifier.children())[:-1]
)

feature_extractor.eval()

print("Classifier loaded successfully.")


# ============================================================
# 7. LOAD SEGMENTATION MODEL
# ============================================================

print("\nLoading Enhanced ResNet18 U-Net...")

seg_model = EnhancedResNetUNet()

segmentation_state = torch.load(
    SEGMENTATION_CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

seg_model.load_state_dict(
    segmentation_state,
    strict=True
)

seg_model = seg_model.to(DEVICE)
seg_model.eval()

print("Segmentation model loaded successfully.")


# ============================================================
# 8. EXTRACT MORPHOLOGY AND RELIABILITY FEATURES
# ============================================================

def extract_mask_features(probability):

    probability = np.clip(
        probability.astype(np.float32),
        1e-7,
        1 - 1e-7
    )

    mask = (
        probability >= 0.5
    ).astype(np.uint8)

    total_pixels = mask.size

    area = int(mask.sum())

    area_ratio = area / total_pixels

    # 1. Binary prediction entropy

    entropy_map = -(
        probability * np.log(probability) +
        (1 - probability) * np.log(1 - probability)
    )

    mean_entropy = float(
        entropy_map.mean()
    )

    # 2. Mean probability

    mean_probability = float(
        probability.mean()
    )

    # 3. Mean confidence

    mean_confidence = float(
        np.mean(
            np.maximum(
                probability,
                1 - probability
            )
        )
    )

    # 4. Connected components

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            8
        )
    )

    component_count = max(count - 1, 0)

    if component_count > 0:

        component_areas = stats[
            1:,
            cv2.CC_STAT_AREA
        ]

        largest_component = int(
            component_areas.max()
        )

        largest_component_ratio = (
            largest_component / max(area, 1)
        )

    else:

        largest_component = 0
        largest_component_ratio = 0.0

    # 5. Contour and perimeter

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    perimeter = 0.0

    if contours:

        largest_contour = max(
            contours,
            key=cv2.contourArea
        )

        perimeter = float(
            cv2.arcLength(
                largest_contour,
                True
            )
        )

    # 6. Compactness

    compactness = (
        (4 * np.pi * area) / (perimeter ** 2)
        if perimeter > 0 else 0.0
    )

    # 7. Boundary irregularity

    boundary_irregularity = (
        (perimeter ** 2) / (4 * np.pi * area)
        if area > 0 else 0.0
    )

    return {

        "mask_area": area,

        "mask_area_ratio": area_ratio,

        "mask_perimeter": perimeter,

        "mask_compactness": compactness,

        "boundary_irregularity": boundary_irregularity,

        "component_count": component_count,

        "largest_component_ratio": largest_component_ratio,

        "mean_probability": mean_probability,

        "mean_confidence": mean_confidence,

        "mean_entropy": mean_entropy
    }


# ============================================================
# 9. FEATURE EXTRACTION FOR EACH SPLIT
# ============================================================

def process_split(metadata, split_name):

    rows = []

    output_path = os.path.join(
        OUTPUT_DIR,
        f"{split_name}_features.csv"
    )

    total = len(metadata)

    print("\n" + "=" * 55)
    print(f"STARTING {split_name.upper()} EXTRACTION")
    print("Total images:", total)
    print("=" * 55)

    for index, row in metadata.iterrows():

        try:

            # Load image

            image = Image.open(
                row["image_path"]
            ).convert("RGB")

            # Classifier preprocessing

            classifier_input = (
                classifier_transform(image)
                .unsqueeze(0)
                .to(DEVICE)
            )

            # Segmentation preprocessing

            segmentation_input = (
                segmentation_transform(image)
                .unsqueeze(0)
                .to(DEVICE)
            )

            # Extract both branches

            with torch.inference_mode():

                image_features = (
                    feature_extractor(
                        classifier_input
                    )
                    .flatten(start_dim=1)
                    .cpu()
                    .numpy()[0]
                )

                segmentation_logits = seg_model(
                    segmentation_input
                )

                probability = torch.sigmoid(
                    segmentation_logits
                )[0, 0].cpu().numpy()

            # Verify feature dimension

            if len(image_features) != 512:

                raise ValueError(
                    "Image feature dimension mismatch."
                )

            # Extract mask features

            morphology = extract_mask_features(
                probability
            )

            # Construct record

            record = {

                "image_id": row["image_id"],

                "lesion_id": row["lesion_id"],

                "label": row["dx"],

                "image_path": row["image_path"]
            }

            # Add 512 image features

            for j, value in enumerate(image_features):

                record[
                    f"img_feature_{j}"
                ] = float(value)

            # Add 10 mask features

            record.update(morphology)

            rows.append(record)

            # Save progress every 50 images

            if len(rows) % 50 == 0:

                pd.DataFrame(rows).to_csv(
                    output_path,
                    index=False
                )

                print(
                    f"{split_name}: "
                    f"{len(rows)}/{total} processed"
                )

        except Exception as error:

            print(
                f"ERROR: {split_name} | "
                f"{row['image_id']} | {error}"
            )

    # Save final result

    result = pd.DataFrame(rows)

    result.to_csv(
        output_path,
        index=False
    )

    # Final report

    print("\n" + "=" * 55)
    print(f"{split_name.upper()} EXTRACTION COMPLETE")
    print("=" * 55)

    print("Expected images:", total)

    print("Successfully processed:", len(result))

    print("Failed images:", total - len(result))

    print("Total columns:", len(result.columns))

    print("Saved file:", output_path)

    if len(result) != total:

        print(
            "WARNING: Some images failed. "
            "Do not train until these are investigated."
        )

    return result


# ============================================================
# 10. RUN TRAIN, VALIDATION AND TEST EXTRACTION
# ============================================================

results = {}

for split_name in [
    "train",
    "validation",
    "test"
]:

    results[split_name] = process_split(
        splits[split_name],
        split_name
    )


# ============================================================
# 11. FINAL EXTRACTION SUMMARY
# ============================================================

print("\n\n")
print("=" * 60)
print("HAM10000 FEATURE EXTRACTION SUMMARY")
print("=" * 60)

for split_name, result in results.items():

    expected = len(splits[split_name])

    print(f"\n{split_name.upper()}")

    print("Expected:", expected)

    print("Processed:", len(result))

    print("Columns:", len(result.columns))

    print(
        "Class distribution:"
    )

    if not result.empty:
        print(
            result["label"].value_counts().sort_index()
        )

    if len(result) == expected and len(result.columns) == 526:
        print("STATUS: PASSED")
    else:
        print("STATUS: NEEDS INVESTIGATION")


print("\nAll extraction jobs finished.")
print("Output directory:", OUTPUT_DIR)
