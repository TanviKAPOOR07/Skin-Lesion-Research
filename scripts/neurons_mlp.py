
import numpy as np
import os
import csv
import matplotlib.pyplot as plt

np.random.seed(42)

os.makedirs("outputs/neural_network", exist_ok=True)
os.makedirs("checkpoints/neural_network", exist_ok=True)

print("=" * 55)
print("NEURONS AND MULTI-LAYER PERCEPTRON")
print("=" * 55)

# --------------------------------------------------
# 1. MCCULLOCH-PITTS NEURON
# --------------------------------------------------

print("\n1. MCCULLOCH-PITTS NEURON")

def mcculloch_pitts(inputs, weights, threshold):
    weighted_sum = np.dot(inputs, weights)
    output = 1 if weighted_sum >= threshold else 0
    return output

inputs = np.array([1, 1])
weights = np.array([1, 1])
threshold = 2

mp_output = mcculloch_pitts(inputs, weights, threshold)

print("Inputs:", inputs)
print("Weights:", weights)
print("Threshold:", threshold)
print("Neuron output:", mp_output)

# --------------------------------------------------
# 2. SIGMOID ACTIVATION FUNCTION
# --------------------------------------------------

print("\n2. SIGMOID ACTIVATION FUNCTION")

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))

values = np.array([-2, -1, 0, 1, 2])

print("Input values:", values)
print("Sigmoid outputs:", sigmoid(values))

# --------------------------------------------------
# 3. XOR DATASET
# --------------------------------------------------

print("\n3. XOR DATASET")

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=float)

print("Input:\n", X)
print("Expected output:\n", y)

# --------------------------------------------------
# 4. MLP INITIALIZATION
# Architecture: 2 input -> 4 hidden -> 1 output
# --------------------------------------------------

print("\n4. MLP INITIALIZATION")

input_neurons = 2
hidden_neurons = 4
output_neurons = 1

W1 = np.random.randn(input_neurons, hidden_neurons) * 0.5
b1 = np.zeros((1, hidden_neurons))

W2 = np.random.randn(hidden_neurons, output_neurons) * 0.5
b2 = np.zeros((1, output_neurons))

learning_rate = 0.5
epochs = 10000

print("Input neurons:", input_neurons)
print("Hidden neurons:", hidden_neurons)
print("Output neurons:", output_neurons)

# --------------------------------------------------
# 5. FORWARD PROPAGATION
# --------------------------------------------------

print("\n5. FORWARD PROPAGATION")

def forward_propagation(X, W1, b1, W2, b2):
    z1 = np.dot(X, W1) + b1
    a1 = sigmoid(z1)

    z2 = np.dot(a1, W2) + b2
    a2 = sigmoid(z2)

    return z1, a1, z2, a2

# --------------------------------------------------
# 6. TRAINING USING BACKPROPAGATION
# --------------------------------------------------

print("\n6. BACKPROPAGATION AND TRAINING")

loss_history = []

for epoch in range(epochs):

    # Forward pass
    z1, a1, z2, a2 = forward_propagation(
        X, W1, b1, W2, b2
    )

    # Mean Squared Error
    loss = np.mean((y - a2) ** 2)
    loss_history.append(loss)

    # Output layer gradients
    m = X.shape[0]

    dz2 = (2 / m) * (a2 - y) * a2 * (1 - a2)

    dW2 = np.dot(a1.T, dz2)
    db2 = np.sum(dz2, axis=0, keepdims=True)

    # Hidden layer gradients
    dz1 = np.dot(dz2, W2.T) * a1 * (1 - a1)

    dW1 = np.dot(X.T, dz1)
    db1 = np.sum(dz1, axis=0, keepdims=True)

    # Update weights and biases
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    if (epoch + 1) % 2000 == 0:
        print(
            f"Epoch {epoch + 1}/{epochs}, "
            f"Loss: {loss:.6f}"
        )

# --------------------------------------------------
# 7. FINAL PREDICTIONS
# --------------------------------------------------

print("\n7. FINAL PREDICTIONS")

_, _, _, predictions = forward_propagation(
    X, W1, b1, W2, b2
)

binary_predictions = (predictions >= 0.5).astype(int)

for i in range(len(X)):
    print(
        f"Input: {X[i]} | "
        f"Expected: {int(y[i, 0])} | "
        f"Predicted: {int(binary_predictions[i, 0])} | "
        f"Probability: {predictions[i, 0]:.4f}"
    )

accuracy = np.mean(binary_predictions == y) * 100

print("\nTraining accuracy:", accuracy, "%")

# --------------------------------------------------
# 8. SAVE TRAINING LOG
# --------------------------------------------------

log_path = "outputs/neural_network/mlp_training_log.csv"

with open(log_path, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Epoch", "Loss"])

    for epoch, loss in enumerate(loss_history, start=1):
        writer.writerow([epoch, loss])

# --------------------------------------------------
# 9. LOSS CURVE
# --------------------------------------------------

plt.figure(figsize=(8, 5))
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.title("MLP Training Loss Curve")
plt.grid(True)

plt.tight_layout()
plt.savefig(
    "outputs/neural_network/mlp_loss_curve.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 10. SAVE TRAINED WEIGHTS
# --------------------------------------------------

np.savez(
    "checkpoints/neural_network/mlp_weights.npz",
    W1=W1,
    b1=b1,
    W2=W2,
    b2=b2
)

print("\nSaved files:")
print(log_path)
print("outputs/neural_network/mlp_loss_curve.png")
print("checkpoints/neural_network/mlp_weights.npz")

print("\n" + "=" * 55)
print("NEURONS AND MLP COMPLETED")
print("=" * 55)
