
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score


# ==================================================
# CONFIGURATION
# ==================================================

SEED = 42
TRIALS = 10

BASE = "outputs/fusion"
CHECKPOINT_DIR = "checkpoints/fusion"

DEVICE = torch.device("cpu")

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

NOISE_LEVELS = [0.0, 0.25, 0.50, 1.0, 1.5]


# ==================================================
# MODEL ARCHITECTURES
# ==================================================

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

    def forward(self, images, masks):

        image_embedding = self.image_branch(images)
        mask_embedding = self.mask_branch(masks)

        gate = self.reliability_gate(masks)

        fused = (
            image_embedding +
            gate * mask_embedding
        )

        return self.classifier(fused), gate


# ==================================================
# LOAD DATA
# ==================================================

print("Loading datasets...")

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


# ==================================================
# FIT SCALERS ON TRAINING DATA ONLY
# ==================================================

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


# ==================================================
# LOAD CHECKPOINTS
# ==================================================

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

for model in [
    image_model,
    standard_model,
    adaptive_model
]:
    model.to(DEVICE)
    model.eval()


# ==================================================
# EVALUATION
# ==================================================

def calculate_metrics(predictions):

    return {
        "accuracy": accuracy_score(
            y_test, predictions
        ),

        "macro_f1": f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )
    }


def predict_image():

    with torch.inference_mode():

        x = torch.tensor(
            X_test_img,
            dtype=torch.float32
        )

        logits = image_model(x)

        return logits.argmax(1).numpy()


def predict_standard(masks):

    combined = np.concatenate(
        [X_test_img, masks],
        axis=1
    )

    with torch.inference_mode():

        x = torch.tensor(
            combined,
            dtype=torch.float32
        )

        logits = standard_model(x)

        return logits.argmax(1).numpy()


def predict_adaptive(masks):

    with torch.inference_mode():

        images = torch.tensor(
            X_test_img,
            dtype=torch.float32
        )

        masks = torch.tensor(
            masks,
            dtype=torch.float32
        )

        logits, gates = adaptive_model(
            images, masks
        )

        predictions = logits.argmax(1).numpy()

        gate_values = gates.numpy().flatten()

    return predictions, gate_values


# ==================================================
# REPEATED EXPERIMENT
# ==================================================

print("\nStarting repeated robustness experiment...")

records = []

image_metrics = calculate_metrics(
    predict_image()
)

for level in NOISE_LEVELS:

    for trial in range(TRIALS):

        if level == 0:

            corrupted = X_test_mask.copy()

        else:

            rng = np.random.default_rng(
                SEED + trial
            )

            noise = rng.normal(
                0,
                level,
                size=X_test_mask.shape
            ).astype(np.float32)

            corrupted = X_test_mask + noise

        standard_predictions = predict_standard(
            corrupted
        )

        adaptive_predictions, gates = predict_adaptive(
            corrupted
        )

        standard_metrics = calculate_metrics(
            standard_predictions
        )

        adaptive_metrics = calculate_metrics(
            adaptive_predictions
        )

        for model_name, metrics, gate_mean in [

            (
                "Image Only",
                image_metrics,
                np.nan
            ),

            (
                "Standard Fusion",
                standard_metrics,
                np.nan
            ),

            (
                "Adaptive Fusion",
                adaptive_metrics,
                float(gates.mean())
            )

        ]:

            records.append({

                "noise_level": level,

                "trial": trial + 1,

                "model": model_name,

                "accuracy": metrics["accuracy"],

                "macro_f1": metrics["macro_f1"],

                "mean_gate": gate_mean
            })

        print(
            f"Noise={level:.2f}, "
            f"Trial={trial + 1}/{TRIALS} completed"
        )


# ==================================================
# SAVE RAW RESULTS
# ==================================================

raw_df = pd.DataFrame(records)

raw_path = (
    f"{BASE}/repeated_robustness_raw.csv"
)

raw_df.to_csv(
    raw_path,
    index=False
)


# ==================================================
# CALCULATE MEAN AND STANDARD DEVIATION
# ==================================================

summary = (
    raw_df
    .groupby(
        ["noise_level", "model"]
    )
    .agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        mean_gate=("mean_gate", "mean")
    )
    .reset_index()
)

summary_path = (
    f"{BASE}/repeated_robustness_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False
)

print("\n" + "=" * 65)
print("REPEATED ROBUSTNESS SUMMARY")
print("=" * 65)

print(
    summary.round(4).to_string(index=False)
)

print("\nRaw results:", raw_path)
print("Summary:", summary_path)

print("\nExperiment completed.")
