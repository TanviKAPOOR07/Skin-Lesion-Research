
import os
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

SEED = 42
IMAGE_SIZE = 64
LATENT_DIM = 64
BATCH_SIZE = 16
EPOCHS = 4
LEARNING_RATE = 0.0005
SAMPLES_PER_CLASS = 30

MINORITY_CLASSES = ["akiec", "df", "vasc"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")

os.makedirs("outputs/vae", exist_ok=True)
os.makedirs("outputs/vae/synthetic_images", exist_ok=True)
os.makedirs("checkpoints/vae", exist_ok=True)

print("=" * 60)
print("CONDITIONAL VARIATIONAL AUTOENCODER")
print("=" * 60)


# --------------------------------------------------
# 2. LOAD TRAINING METADATA
# --------------------------------------------------

print("\n1. LOADING TRAINING DATA")

metadata_path = "outputs/train_metadata.csv"

if not os.path.exists(metadata_path):
    raise FileNotFoundError(
        f"Training metadata not found: {metadata_path}"
    )

df = pd.read_csv(metadata_path)

required_columns = {"image_id", "dx"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        "Training metadata must contain image_id and dx columns."
    )

df = df[df["dx"].isin(MINORITY_CLASSES)].copy()

if df.empty:
    raise ValueError("No minority-class training images found.")

print("Minority training samples:", len(df))
print("Class distribution:")
print(df["dx"].value_counts())


# --------------------------------------------------
# 3. LOCATE IMAGE FILES
# --------------------------------------------------

print("\n2. LOCATING IMAGES")

IMAGE_DIRS = [
    Path("/Users/tanvikapoor/Desktop/dataverse_files/HAM10000_images_part_1"),
    Path("/Users/tanvikapoor/Desktop/dataverse_files/HAM10000_images_part_2")
]

image_lookup = {}

for directory in IMAGE_DIRS:

    if not directory.exists():
        continue

    for path in directory.rglob("*.jpg"):
        image_lookup[path.stem] = str(path)

    for path in directory.rglob("*.jpeg"):
        image_lookup[path.stem] = str(path)

image_paths = []
valid_labels = []

for _, row in df.iterrows():

    image_id = str(row["image_id"])

    # Prefer a valid image_path column if present
    candidate = row.get("image_path", None)

    if isinstance(candidate, str) and os.path.isfile(candidate):
        image_path = candidate
    else:
        image_path = image_lookup.get(image_id)

    if image_path and os.path.isfile(image_path):
        image_paths.append(image_path)
        valid_labels.append(row["dx"])

if len(image_paths) == 0:
    raise FileNotFoundError(
        "No matching HAM10000 images found. "
        "Check IMAGE_DIRS and image_id values."
    )

class_names = MINORITY_CLASSES
class_to_index = {
    name: index for index, name in enumerate(class_names)
}

labels = np.array([
    class_to_index[label] for label in valid_labels
])

print("Images found:", len(image_paths))

for name in class_names:
    print(name, ":", valid_labels.count(name))


# --------------------------------------------------
# 4. DATASET
# --------------------------------------------------

class SkinImageDataset(Dataset):

    def __init__(self, paths, labels):

        self.paths = paths
        self.labels = labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):

        image = Image.open(
            self.paths[index]
        ).convert("RGB")

        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        image = np.asarray(
            image, dtype=np.float32
        ) / 255.0

        image = torch.tensor(
            image.transpose(2, 0, 1),
            dtype=torch.float32
        )

        label = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return image, label


dataset = SkinImageDataset(
    image_paths, labels
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)


# --------------------------------------------------
# 5. CONDITIONAL VAE MODEL
# --------------------------------------------------

print("\n3. BUILDING CONDITIONAL VAE")


class ConditionalVAE(nn.Module):

    def __init__(
        self,
        num_classes=3,
        latent_dim=64
    ):

        super().__init__()

        self.latent_dim = latent_dim

        # Add a class map to the RGB input
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 32, 4, 2, 1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU()
        )

        self.fc = nn.Linear(
            128 * 8 * 8, 256
        )

        self.fc_mu = nn.Linear(
            256, latent_dim
        )

        self.fc_logvar = nn.Linear(
            256, latent_dim
        )

        self.class_embedding = nn.Embedding(
            num_classes, 16
        )

        self.decoder_fc = nn.Linear(
            latent_dim + 16,
            128 * 8 * 8
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                128, 64, 4, 2, 1
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                64, 32, 4, 2, 1
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                32, 3, 4, 2, 1
            ),
            nn.Sigmoid()
        )

    def encode(self, image, label):

        batch_size = image.shape[0]

        class_map = F.one_hot(
            label, num_classes=3
        ).float()

        class_map = class_map.unsqueeze(
            2
        ).unsqueeze(3)

        class_map = class_map.expand(
            batch_size, 3,
            IMAGE_SIZE, IMAGE_SIZE
        )

        combined = torch.cat(
            [image, class_map], dim=1
        )

        encoded = self.encoder(combined)

        encoded = encoded.reshape(
            batch_size, -1
        )

        encoded = F.relu(
            self.fc(encoded)
        )

        mu = self.fc_mu(encoded)
        logvar = self.fc_logvar(encoded)

        return mu, logvar

    def reparameterize(self, mu, logvar):

        std = torch.exp(0.5 * logvar)

        epsilon = torch.randn_like(std)

        return mu + epsilon * std

    def decode(self, z, label):

        class_vector = self.class_embedding(label)

        combined = torch.cat(
            [z, class_vector], dim=1
        )

        decoded = self.decoder_fc(combined)

        decoded = decoded.reshape(
            -1, 128, 8, 8
        )

        return self.decoder(decoded)

    def forward(self, image, label):

        mu, logvar = self.encode(
            image, label
        )

        z = self.reparameterize(
            mu, logvar
        )

        reconstructed = self.decode(
            z, label
        )

        return reconstructed, mu, logvar


model = ConditionalVAE(
    num_classes=len(class_names),
    latent_dim=LATENT_DIM
).to(DEVICE)

print(model)


# --------------------------------------------------
# 6. VAE LOSS
# --------------------------------------------------

def vae_loss(reconstructed, original, mu, logvar):

    reconstruction_loss = F.binary_cross_entropy(
        reconstructed,
        original,
        reduction="sum"
    ) / original.size(0)

    kl_divergence = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp()
    ) / original.size(0)

    total_loss = (
        reconstruction_loss + kl_divergence
    )

    return total_loss, reconstruction_loss, kl_divergence


optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# 7. TRAIN VAE
# --------------------------------------------------

print("\n4. TRAINING VAE")

history = []

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0
    total_reconstruction = 0
    total_kl = 0

    for images, class_labels in loader:

        images = images.to(DEVICE)
        class_labels = class_labels.to(DEVICE)

        optimizer.zero_grad()

        reconstructed, mu, logvar = model(
            images, class_labels
        )

        loss, recon_loss, kl_loss = vae_loss(
            reconstructed,
            images,
            mu,
            logvar
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()
        total_reconstruction += recon_loss.item()
        total_kl += kl_loss.item()

    number_of_batches = len(loader)

    epoch_loss = total_loss / number_of_batches

    epoch_reconstruction = (
        total_reconstruction / number_of_batches
    )

    epoch_kl = total_kl / number_of_batches

    history.append({
        "epoch": epoch + 1,
        "total_loss": epoch_loss,
        "reconstruction_loss": epoch_reconstruction,
        "kl_divergence": epoch_kl
    })

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Total Loss: {epoch_loss:.2f} | "
        f"Reconstruction: {epoch_reconstruction:.2f} | "
        f"KL: {epoch_kl:.2f}"
    )


# --------------------------------------------------
# 8. SAVE MODEL AND TRAINING HISTORY
# --------------------------------------------------

checkpoint_path = (
    "checkpoints/vae/conditional_vae.pth"
)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "latent_dim": LATENT_DIM,
        "image_size": IMAGE_SIZE
    },
    checkpoint_path
)

pd.DataFrame(history).to_csv(
    "outputs/vae/training_history.csv",
    index=False
)

print("\nSaved:", checkpoint_path)


# --------------------------------------------------
# 9. GENERATE SYNTHETIC IMAGES
# --------------------------------------------------

print("\n5. GENERATING SYNTHETIC MINORITY SAMPLES")

model.eval()

generation_records = []

with torch.no_grad():

    for class_index, class_name in enumerate(class_names):

        labels_for_generation = torch.full(
            (SAMPLES_PER_CLASS,),
            class_index,
            dtype=torch.long
        )

        z = torch.randn(
            SAMPLES_PER_CLASS,
            LATENT_DIM
        )

        generated = model.decode(
            z.to(DEVICE),
            labels_for_generation.to(DEVICE)
        )

        generated = generated.cpu().numpy()

        # Save a grid of generated samples
        fig, axes = plt.subplots(
            5, 6, figsize=(9, 8)
        )

        for i, ax in enumerate(axes.flat):

            image = generated[i].transpose(
                1, 2, 0
            )

            ax.imshow(
                np.clip(image, 0, 1)
            )

            ax.axis("off")

            generation_records.append({
                "class": class_name,
                "sample_number": i + 1,
                "synthetic": True
            })

        fig.suptitle(
            f"Synthetic VAE Samples - {class_name}"
        )

        plt.tight_layout()

        output_path = (
            f"outputs/vae/synthetic_images/"
            f"synthetic_{class_name}.png"
        )

        plt.savefig(
            output_path,
            dpi=200
        )

        plt.close()

        print("Generated:", output_path)


# --------------------------------------------------
# 10. LATENT SPACE VISUALIZATION
# --------------------------------------------------

print("\n6. GENERATING LATENT SPACE VISUALIZATION")

latent_values = []
latent_labels = []

with torch.no_grad():

    for images, class_labels in loader:

        images = images.to(DEVICE)
        class_labels = class_labels.to(DEVICE)

        mu, logvar = model.encode(
            images, class_labels
        )

        latent_values.append(
            mu.cpu().numpy()
        )

        latent_labels.extend(
            class_labels.cpu().numpy()
        )

latent_values = np.concatenate(
    latent_values, axis=0
)

latent_labels = np.array(
    latent_labels
)

plt.figure(figsize=(9, 6))

for class_index, class_name in enumerate(class_names):

    selected = (
        latent_labels == class_index
    )

    plt.scatter(
        latent_values[selected, 0],
        latent_values[selected, 1],
        label=class_name,
        alpha=0.6
    )

plt.xlabel("Latent Dimension 1")
plt.ylabel("Latent Dimension 2")
plt.title("VAE Latent Space - Minority Classes")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "outputs/vae/latent_space.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 11. SAVE GENERATION RECORDS
# --------------------------------------------------

pd.DataFrame(generation_records).to_csv(
    "outputs/vae/synthetic_generation_log.csv",
    index=False
)

config = {
    "seed": SEED,
    "image_size": IMAGE_SIZE,
    "latent_dimension": LATENT_DIM,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "classes": class_names,
    "synthetic_samples_per_class": SAMPLES_PER_CLASS,
    "training_samples": len(dataset)
}

with open(
    "outputs/vae/vae_config.json",
    "w"
) as file:

    json.dump(config, file, indent=4)


# --------------------------------------------------
# 12. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("VAE AUGMENTATION COMPLETED")
print("=" * 60)

print("Conditional VAE training       : DONE")
print("Reconstruction loss            : DONE")
print("KL divergence                  : DONE")
print("Synthetic image generation     : DONE")
print("Latent space visualization     : DONE")

print("\nSynthetic samples generated:")

for class_name in class_names:
    print(
        class_name, ":", SAMPLES_PER_CLASS
    )

print("\nSaved:")
print(checkpoint_path)
print("outputs/vae/training_history.csv")
print("outputs/vae/latent_space.png")
print("outputs/vae/synthetic_generation_log.csv")
print("outputs/vae/vae_config.json")

print("\nAll VAE experiments completed.")
