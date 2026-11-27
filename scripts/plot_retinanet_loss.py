
import json
from pathlib import Path
import matplotlib.pyplot as plt

# Load actual training history
history_path = Path(
    "outputs/detection/improved_retinanet_history.json"
)

with open(history_path, "r") as f:
    history = json.load(f)

epochs = [item["epoch"] for item in history]

train_loss = [
    item["train_loss"] for item in history
]

val_loss = [
    item["validation_loss"] for item in history
]

# Plot training and validation loss
plt.figure(figsize=(9, 5))

plt.plot(
    epochs,
    train_loss,
    marker="o",
    linewidth=2,
    label="Training Loss"
)

plt.plot(
    epochs,
    val_loss,
    marker="s",
    linewidth=2,
    label="Validation Loss"
)

plt.title("RetinaNet Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.xticks(epochs)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()

plt.tight_layout()

# Save graph
output_path = Path(
    "outputs/detection/retinanet_loss_curve.png"
)

plt.savefig(output_path, dpi=300)
plt.show()

print("Graph saved at:", output_path)
print("Best epoch:", min(
    history,
    key=lambda x: x["validation_loss"]
)["epoch"])
