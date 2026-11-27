
import pandas as pd
import numpy as np

path = "outputs/fusion/combined_features_100.csv"
df = pd.read_csv(path)

print("=" * 50)
print("FUSION DATASET VALIDATION")
print("=" * 50)

print("\n1. Dataset shape:", df.shape)

print("\n2. Class distribution:")
print(df["label"].value_counts())

print("\n3. Unique lesions:", df["lesion_id"].nunique())
print("Unique images:", df["image_id"].nunique())

print("\n4. Duplicate image IDs:", df["image_id"].duplicated().sum())

print("\n5. Missing values:", df.isna().sum().sum())

feature_cols = [
    c for c in df.columns if c.startswith("img_feature_")
]

print("\n6. Image feature dimensions:", len(feature_cols))

features = df[feature_cols].to_numpy()

print("All image features finite:", np.isfinite(features).all())

print("\n7. Mask reliability ranges:")

cols = [
    "mask_area_ratio",
    "mean_entropy",
    "mean_confidence",
    "component_count",
    "largest_component_ratio"
]

print(df[cols].describe())

print("\n8. Suspicious masks:")

suspicious = df[
    (df["mask_area_ratio"] < 0.01) |
    (df["mask_area_ratio"] > 0.80) |
    (df["component_count"] > 10)
]

print("Suspicious image count:", len(suspicious))

print(
    suspicious[
        ["image_id", "label", "mask_area_ratio", "component_count"]
    ].head(15).to_string(index=False)
)

print("\nValidation completed.")
