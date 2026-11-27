
import numpy as np
import matplotlib.pyplot as plt
import os
import csv

np.random.seed(42)

os.makedirs("outputs/optimization", exist_ok=True)

print("=" * 60)
print("OPTIMIZATION ALGORITHMS")
print("=" * 60)

# --------------------------------------------------
# 1. OBJECTIVE FUNCTION
# --------------------------------------------------

# Minimize f(w) = (w - 5)^2
# Minimum occurs at w = 5

def loss_function(w):
    return (w - 5) ** 2

def gradient(w):
    return 2 * (w - 5)


# --------------------------------------------------
# 2. BATCH GRADIENT DESCENT
# --------------------------------------------------

def batch_gradient_descent(start, lr, epochs):
    w = start
    history = []

    for epoch in range(epochs):
        grad = gradient(w)
        w = w - lr * grad
        history.append(loss_function(w))

    return w, history


# --------------------------------------------------
# 3. STOCHASTIC GRADIENT DESCENT
# --------------------------------------------------

def stochastic_gradient_descent(start, lr, epochs):
    w = start
    history = []

    # Simulated noisy individual-sample gradients
    rng = np.random.default_rng(42)

    for epoch in range(epochs):
        noise = rng.normal(0, 0.5)
        grad = gradient(w) + noise
        w = w - lr * grad
        history.append(loss_function(w))

    return w, history


# --------------------------------------------------
# 4. MOMENTUM
# --------------------------------------------------

def momentum_optimizer(start, lr, epochs, beta=0.9):
    w = start
    velocity = 0
    history = []

    for epoch in range(epochs):
        grad = gradient(w)

        velocity = beta * velocity + lr * grad
        w = w - velocity

        history.append(loss_function(w))

    return w, history


# --------------------------------------------------
# 5. NESTEROV ACCELERATED GRADIENT
# --------------------------------------------------

def nesterov_optimizer(start, lr, epochs, beta=0.9):
    w = start
    velocity = 0
    history = []

    for epoch in range(epochs):

        lookahead = w - beta * velocity
        grad = gradient(lookahead)

        velocity = beta * velocity + lr * grad
        w = w - velocity

        history.append(loss_function(w))

    return w, history


# --------------------------------------------------
# 6. RUN ALL OPTIMIZERS
# --------------------------------------------------

print("\n1. RUNNING OPTIMIZERS")

start = -5.0
learning_rate = 0.05
epochs = 100

results = {}

results["Batch Gradient Descent"] = batch_gradient_descent(
    start, learning_rate, epochs
)

results["Stochastic Gradient Descent"] = stochastic_gradient_descent(
    start, learning_rate, epochs
)

results["Momentum"] = momentum_optimizer(
    start, learning_rate, epochs
)

results["Nesterov"] = nesterov_optimizer(
    start, learning_rate, epochs
)


# --------------------------------------------------
# 7. DISPLAY RESULTS
# --------------------------------------------------

print("\n2. OPTIMIZER RESULTS")

for name, (final_w, history) in results.items():
    print("\nOptimizer:", name)
    print("Final weight:", round(final_w, 6))
    print("Final loss:", round(history[-1], 8))


# --------------------------------------------------
# 8. SAVE LOSS HISTORY
# --------------------------------------------------

csv_path = "outputs/optimization/optimizer_comparison.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Epoch",
        "Batch Gradient Descent",
        "Stochastic Gradient Descent",
        "Momentum",
        "Nesterov"
    ])

    for i in range(epochs):
        writer.writerow([
            i + 1,
            results["Batch Gradient Descent"][1][i],
            results["Stochastic Gradient Descent"][1][i],
            results["Momentum"][1][i],
            results["Nesterov"][1][i]
        ])

print("\nSaved:", csv_path)


# --------------------------------------------------
# 9. COMPARISON GRAPH
# --------------------------------------------------

plt.figure(figsize=(10, 6))

for name, (final_w, history) in results.items():
    plt.plot(history, label=name)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Comparison of Optimization Algorithms")
plt.legend()
plt.grid(True)

plt.tight_layout()

graph_path = "outputs/optimization/optimizer_comparison.png"

plt.savefig(graph_path, dpi=300)
plt.close()

print("Saved:", graph_path)


# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("OPTIMIZATION ALGORITHMS COMPLETED")
print("=" * 60)

print("Batch Gradient Descent       : DONE")
print("Stochastic Gradient Descent  : DONE")
print("Momentum                     : DONE")
print("Nesterov Accelerated Gradient: DONE")

print("\nTarget minimum weight: 5")
print("Target minimum loss: 0")

print("\nAll experiments completed successfully.")
