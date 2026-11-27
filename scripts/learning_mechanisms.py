
import numpy as np
import matplotlib.pyplot as plt
import os
import csv

np.random.seed(42)

os.makedirs("outputs/learning_mechanisms", exist_ok=True)

print("=" * 60)
print("LEARNING MECHANISMS")
print("=" * 60)

# --------------------------------------------------
# 1. HEBBIAN LEARNING
# --------------------------------------------------

print("\n1. HEBBIAN LEARNING")

# Hebbian rule: weight change = learning rate * input * output

X = np.array([1.0, 0.5, 0.8])
learning_rate = 0.1
output = 1.0

weights = np.zeros(3)

weights += learning_rate * X * output

print("Input:", X)
print("Updated weights:", weights)


# --------------------------------------------------
# 2. MODIFIED HEBBIAN LEARNING (OJA'S RULE)
# --------------------------------------------------

print("\n2. MODIFIED HEBBIAN LEARNING")

# Oja's rule: Δw = lr * y * (x - y*w)

weights = np.array([0.1, 0.2, 0.3])
output = np.dot(X, weights)

oja_update = learning_rate * output * (
    X - output * weights
)

weights += oja_update

print("Updated weights:", weights)


# --------------------------------------------------
# 3. COMPETITIVE LEARNING
# --------------------------------------------------

print("\n3. COMPETITIVE LEARNING")

data = np.array([
    [1.0, 1.0],
    [1.2, 0.9],
    [0.9, 1.1],
    [5.0, 5.0],
    [5.2, 4.9],
    [4.9, 5.1]
])

# Two neurons compete to represent input patterns
neurons = np.array([
    [0.5, 0.5],
    [4.5, 4.5]
])

competitive_lr = 0.2

for sample in data:
    distances = np.linalg.norm(neurons - sample, axis=1)

    winner = np.argmin(distances)

    neurons[winner] += competitive_lr * (
        sample - neurons[winner]
    )

    print("Input:", sample, "Winner neuron:", winner)

print("Final neuron weights:\n", neurons)


# --------------------------------------------------
# 4. ERROR-CORRECTION LEARNING
# --------------------------------------------------

print("\n4. ERROR-CORRECTION LEARNING")

# Simple linear neuron trained with delta rule

inputs = np.array([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0]
])

targets = np.array([0.0, 1.0, 1.0, 2.0])

weights = np.zeros(2)
bias = 0.0
lr = 0.1

error_history = []

for epoch in range(500):

    total_error = 0

    for sample, target in zip(inputs, targets):

        prediction = np.dot(sample, weights) + bias
        error = target - prediction

        weights += lr * error * sample
        bias += lr * error

        total_error += error ** 2

    error_history.append(total_error / len(inputs))

print("Final weights:", weights)
print("Final bias:", bias)
print("Final MSE:", error_history[-1])


# --------------------------------------------------
# 5. BOLTZMANN ENERGY-BASED DEMONSTRATION
# --------------------------------------------------

print("\n5. BOLTZMANN ENERGY-BASED DEMONSTRATION")

# Two binary units: 4 possible states
# Illustrative energy model with no model training

states = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

biases = np.array([0.5, 0.5])
interaction_weight = 1.0
temperature = 1.0

energies = []

for state in states:

    energy = -(
        np.dot(biases, state)
        + interaction_weight * state[0] * state[1]
    )

    energies.append(energy)

energies = np.array(energies)

# Lower energy states receive higher probability
probabilities = np.exp(-energies / temperature)
probabilities /= np.sum(probabilities)

for state, energy, probability in zip(
    states, energies, probabilities
):
    print(
        "State:", state,
        "Energy:", round(energy, 4),
        "Probability:", round(probability, 4)
    )


# --------------------------------------------------
# 6. SAVE LEARNING RESULTS
# --------------------------------------------------

csv_path = "outputs/learning_mechanisms/learning_results.csv"

with open(csv_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow(["Mechanism", "Result"])

    writer.writerow(["Hebbian", str(weights)])
    writer.writerow(["Oja", "Modified Hebbian rule implemented"])
    writer.writerow(["Competitive", str(neurons)])
    writer.writerow(["Error Correction", str(error_history[-1])])
    writer.writerow(["Boltzmann", str(probabilities)])

print("\nSaved:", csv_path)


# --------------------------------------------------
# 7. ERROR GRAPH
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(error_history)

plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.title("Error-Correction Learning Curve")

plt.grid(True)
plt.tight_layout()

graph_path = (
    "outputs/learning_mechanisms/error_correction_curve.png"
)

plt.savefig(graph_path, dpi=300)
plt.close()

print("Saved:", graph_path)


# --------------------------------------------------
# 8. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("LEARNING MECHANISMS COMPLETED")
print("=" * 60)

print("Hebbian Learning              : DONE")
print("Modified Hebbian / Oja Rule   : DONE")
print("Competitive Learning          : DONE")
print("Error-Correction Learning     : DONE")
print("Boltzmann Energy Demonstration: DONE")

print("\nAll demonstrations completed successfully.")
