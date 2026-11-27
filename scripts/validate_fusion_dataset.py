
import os
import numpy as np
import pandas as pd

BASE = "outputs/fusion"

FILES = {
    "train": f"{BASE}/train_features.csv",
    "validation": f"{BASE}/validation_features.csv",
    "test": f"{BASE}/test_features.csv"
}

EXPECTED_COUNTS = {
    "train": 7151,
    "validation": 1431,
    "test": 1431
}

EXPECTED_CLASSES = {
    "akiec", "bcc", "bkl", "df",
    "mel", "nv", "vasc"
}

datasets = {}

print("=" * 60)
print("FUSION DATASET VALIDATION")
print("=" * 60)

for name, path in FILES.items():

    df = pd.read_csv(path)
    datasets[name] = df

    print(f"\n{name.upper()}")

    print("Shape:", df.shape)

    print("Expected rows:", EXPECTED_COUNTS[name])
    print("Actual rows:", len(df))

    print("Expected columns: 526")
    print("Actual columns:", len(df.columns))

    assert len(df) == EXPECTED_COUNTS[name], (
        f"{name}: incorrect row count"
    )

    assert len(df.columns) == 526, (
        f"{name}: incorrect feature count"
    )

    assert df["image_id"].is_unique, (
        f"{name}: duplicate image IDs"
    )

    assert df["lesion_id"].notna().all()
    assert df["label"].notna().all()

    classes = set(df["label"].unique())

    assert classes == EXPECTED_CLASSES, (
        f"{name}: missing or unexpected classes: {classes}"
    )

    feature_cols = [
        c for c in df.columns
        if c.startswith("img_feature_")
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

    assert len(feature_cols) == 512
    assert all(c in df.columns for c in mask_cols)

    numeric = df[feature_cols + mask_cols].to_numpy(
        dtype=np.float64
    )

    assert np.isfinite(numeric).all(), (
        f"{name}: NaN or infinite feature values"
    )

    print("Image features:", len(feature_cols))
    print("Mask features:", len(mask_cols))
    print("Missing values:", df.isna().sum().sum())
    print("Duplicate images:", df["image_id"].duplicated().sum())
    print("Class distribution:")
    print(df["label"].value_counts().sort_index())
    print("STATUS: PASSED")


# ==================================================
# LESION AND IMAGE LEAKAGE CHECK
# ==================================================

print("\n" + "=" * 60)
print("LEAKAGE VALIDATION")
print("=" * 60)

for a, b in [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test")
]:

    lesion_overlap = (
        set(datasets[a]["lesion_id"]) &
        set(datasets[b]["lesion_id"])
    )

    image_overlap = (
        set(datasets[a]["image_id"]) &
        set(datasets[b]["image_id"])
    )

    print(f"\n{a} vs {b}")

    print("Lesion overlap:", len(lesion_overlap))
    print("Image overlap:", len(image_overlap))

    assert len(lesion_overlap) == 0
    assert len(image_overlap) == 0


# ==================================================
# RELIABILITY FEATURE SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("MASK RELIABILITY SUMMARY")
print("=" * 60)

reliability_cols = [
    "mask_area_ratio",
    "mean_entropy",
    "mean_confidence",
    "component_count",
    "largest_component_ratio",
    "mean_probability"
]

print(
    datasets["train"][reliability_cols].describe()
)

print("\n" + "=" * 60)
print("ALL VALIDATION CHECKS PASSED")
print("=" * 60)
