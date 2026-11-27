
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
DEVICE = torch.device("cpu")

BASE = "outputs/fusion"
CHECKPOINT_DIR = "checkpoints/fusion"

os.makedirs(BASE, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

torch.set_num_threads(2)

CLASSES = [
    "akiec", "bcc", "bkl", "df",
    "mel", "nv", "vasc"
]

LABEL_TO_ID = {
    name: i for i, name in enumerate(CLASSES)
}

IMAGE_COLUMNS = [
    f"img_feature_{i}" for i in range(512)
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
# 2. LOAD DATA
# ============================================================

print("Loading feature datasets...")

train_df = pd.read_csv(
    f"{BASE}/train_features.csv"
)

test_df = pd.read_csv(
    f"{BASE}/test_features.csv"
)

X_train_img = train_df[IMAGE_COLUMNS].values.astype(
    np.float32
)

X_train_mask = train_df[MASK_COLUMNS].values.astype(
    np.float32
)

X_test_img = test_df[IMAGE_COLUMNS].values.astype(
    np.float32
)

X_test_mask = test_df[MASK_COLUMNS].values.astype(
    np.float32
)

y_test = test_df["label"].map(
    LABEL_TO_ID
).values.astype(np.int64)


# ============================================================
# 3. FIT SCALERS ON TRAINING DATA ONLY
# ============================================================

print("Fitting scalers on training data...")

image_scaler = StandardScaler()
mask_scaler = StandardScaler()

image_scaler.fit(X_train_img)
mask_scaler.fit(X_train_mask)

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


# ============================================================
# 4. MODEL ARCHITECTURES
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


class AdaptiveFusionModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.image_branch = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.25)
        )

        self.mask_branch = nn.Sequential(
            nn.Linear(10, 64),
            nn.ReLU(),

            nn.Linear(64, 128),
            nn.ReLU()
        )

        self.reliability_gate = nn.Sequential(
            nn.Linear(10, 32),
            nn.ReLU(),

            nn.Linear(32, 1),
            nn.Sigmoid()
        )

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

        fused = (
            image_embedding +
            gate * mask_embedding
        )

        return self.classifier(fused), gate


# ============================================================
# 5. LOAD TRAINED CHECKPOINTS
# ============================================================

print("Loading trained models...")

image_model = ImageOnlyModel()

standard_model = StandardFusionModel()

adaptive_model = AdaptiveFusionModel()

image_model.load_state_dict(
    torch.load(
        f"{CHECKPOINT_DIR}/image_only.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

standard_model.load_state_dict(
    torch.load(
        f"{CHECKPOINT_DIR}/standard_fusion.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

adaptive_model.load_state_dict(
    torch.load(
        f"{CHECKPOINT_DIR}/adaptive_fusion.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

models = [
    image_model,
    standard_model,
    adaptive_model
]

for model in models:
    model.to(DEVICE)
    model.eval()

print("All checkpoints loaded successfully.")


# ============================================================
# 6. CONTROLLED FEATURE CORRUPTION
# ============================================================

def corrupt_mask_features(
    mask_features,
    noise_level,
    seed
):
    """
    Applies Gaussian perturbation in standardized
    mask-feature space.

    This simulates feature measurement uncertainty.
    It does NOT simulate actual segmentation mask errors.
    """

    rng = np.random.default_rng(seed)

    noise = rng.normal(
        loc=0.0,
        scale=noise_level,
        size=mask_features.shape
    ).astype(np.float32)

    corrupted = mask_features + noise

    return corrupted


# ============================================================
# 7. EVALUATION FUNCTION
# ============================================================

def evaluate_image_model():

    with torch.inference_mode():

        x = torch.tensor(
            X_test_img,
            dtype=torch.float32,
            device=DEVICE
        )

        logits = image_model(x)

        predictions = logits.argmax(
            dim=1
        ).cpu().numpy()

    return predictions


def evaluate_standard(mask_features):

    combined = np.concatenate(
        [X_test_img, mask_features],
        axis=1
    )

    with torch.inference_mode():

        x = torch.tensor(
            combined,
            dtype=torch.float32,
            device=DEVICE
        )

        logits = standard_model(x)

        predictions = logits.argmax(
            dim=1
        ).cpu().numpy()

    return predictions


def evaluate_adaptive(mask_features):

    with torch.inference_mode():

        image_tensor = torch.tensor(
            X_test_img,
            dtype=torch.float32,
            device=DEVICE
        )

        mask_tensor = torch.tensor(
            mask_features,
            dtype=torch.float32,
            device=DEVICE
        )

        logits, gates = adaptive_model(
            image_tensor,
            mask_tensor
        )

        predictions = logits.argmax(
            dim=1
        ).cpu().numpy()

        gate_values = gates.cpu().numpy().flatten()

    return predictions, gate_values


def calculate_metrics(predictions):

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    return accuracy, macro_f1, weighted_f1


# ============================================================
# 8. RUN ROBUSTNESS EXPERIMENT
# ============================================================

print("\nStarting feature-level robustness experiment...")

noise_levels = [
    0.0,
    0.25,
    0.50,
    1.00,
    1.50
]

image_predictions = evaluate_image_model()

image_metrics = calculate_metrics(
    image_predictions
)

results = []

for level in noise_levels:

    print("\n" + "=" * 55)
    print("FEATURE NOISE LEVEL:", level)
    print("=" * 55)

    if level == 0.0:

        corrupted_masks = X_test_mask.copy()

    else:

        corrupted_masks = corrupt_mask_features(
            X_test_mask,
            noise_level=level,
            seed=SEED
        )

    standard_predictions = evaluate_standard(
        corrupted_masks
    )

    adaptive_predictions, gate_values = evaluate_adaptive(
        corrupted_masks
    )

    standard_metrics = calculate_metrics(
        standard_predictions
    )

    adaptive_metrics = calculate_metrics(
        adaptive_predictions
    )

    # Image-only model is unaffected by mask features.

    for model_name, metrics in [
        ("Image Only", image_metrics),
        ("Standard Fusion", standard_metrics),
        ("Adaptive Fusion", adaptive_metrics)
    ]:

        results.append({

            "Noise_Level": level,

            "Model": model_name,

            "Accuracy": metrics[0],

            "Macro_F1": metrics[1],

            "Weighted_F1": metrics[2],

            "Mean_Gate": (
                float(gate_values.mean())
                if model_name == "Adaptive Fusion"
                else np.nan
            )
        })

        print(
            f"{model_name:20s} | "
            f"Accuracy: {metrics[0]:.4f} | "
            f"Macro-F1: {metrics[1]:.4f} | "
            f"Weighted-F1: {metrics[2]:.4f}"
        )

    if level > 0:

        print(
            "Adaptive mean gate:",
            round(float(gate_values.mean()), 4)
        )


# ============================================================
# 9. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

output_path = (
    f"{BASE}/feature_robustness_results.csv"
)

results_df.to_csv(
    output_path,
    index=False
)

print("\n" + "=" * 60)
print("ROBUSTNESS EXPERIMENT COMPLETED")
print("=" * 60)

print(
    results_df.to_string(index=False)
)

print("\nSaved:", output_path)


# ============================================================
# 10. PERFORMANCE DROP ANALYSIS
# ============================================================

print("\nPERFORMANCE DROP FROM CLEAN FEATURES")

for model_name in [
    "Image Only",
    "Standard Fusion",
    "Adaptive Fusion"
]:

    subset = results_df[
        results_df["Model"] == model_name
    ]

    clean_score = subset[
        subset["Noise_Level"] == 0.0
    ]["Macro_F1"].iloc[0]

    print("\n", model_name)

    for level in noise_levels[1:]:

        noisy_score = subset[
            subset["Noise_Level"] == level
        ]["Macro_F1"].iloc[0]

        drop = clean_score - noisy_score

        print(
            f"Noise {level:.2f}: "
            f"Macro-F1 change = {drop:+.4f}"
        )

print("\nExperiment finished.")
