
import pandas as pd

files = {
    "train": "outputs/train_metadata.csv",
    "validation": "outputs/val_metadata.csv",
    "test": "outputs/test_metadata.csv"
}

splits = {}

for name, path in files.items():
    df = pd.read_csv(path)
    splits[name] = df

    print(f"\n{'=' * 45}")
    print(f"{name.upper()} SPLIT")
    print("=" * 45)

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    if "dx" in df.columns:
        print("\nClass distribution:")
        print(df["dx"].value_counts().sort_index())

    if "lesion_id" in df.columns:
        print("\nUnique lesions:", df["lesion_id"].nunique())

    if "image_id" in df.columns:
        print("Unique images:", df["image_id"].nunique())

print("\n" + "=" * 45)
print("LEAKAGE CHECK")
print("=" * 45)

for a, b in [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test")
]:
    df_a = splits[a]
    df_b = splits[b]

    if "lesion_id" in df_a.columns and "lesion_id" in df_b.columns:
        overlap = set(df_a["lesion_id"]) & set(df_b["lesion_id"])
        print(f"{a} vs {b} lesion overlap:", len(overlap))

    if "image_id" in df_a.columns and "image_id" in df_b.columns:
        overlap = set(df_a["image_id"]) & set(df_b["image_id"])
        print(f"{a} vs {b} image overlap:", len(overlap))

print("\nSplit verification completed.")
