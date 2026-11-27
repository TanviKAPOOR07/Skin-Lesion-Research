
import numpy as np
import torch

torch.manual_seed(42)
np.random.seed(42)

print("=" * 55)
print("MATHEMATICAL SANDBOX")
print("=" * 55)

# 1. TENSOR CREATION
print("\n1. TENSOR CREATION")

A = torch.tensor([[1., 2.], [3., 4.]])
B = torch.tensor([[5., 6.], [7., 8.]])

print("Tensor A:\n", A)
print("Tensor B:\n", B)

# 2. BROADCASTING
print("\n2. BROADCASTING")

bias = torch.tensor([10., 20.])
result = A + bias

print("A + bias:\n", result)

# 3. INNER PRODUCT
print("\n3. INNER PRODUCT")

x = torch.tensor([1., 2., 3.])
y = torch.tensor([4., 5., 6.])

print("Inner product:", torch.dot(x, y).item())

# 4. MATRIX MULTIPLICATION
print("\n4. MATRIX MULTIPLICATION")

matrix_result = torch.matmul(A, B)
print("A @ B:\n", matrix_result)

# 5. RESHAPING
print("\n5. RESHAPING")

tensor = torch.arange(12)
reshaped = tensor.reshape(3, 4)

print("Original:", tensor)
print("Reshaped:\n", reshaped)

# 6. SINGULAR VALUE DECOMPOSITION (SVD)
print("\n6. SINGULAR VALUE DECOMPOSITION")

matrix = torch.tensor([
    [3., 1.],
    [1., 3.]
])

U, S, Vh = torch.linalg.svd(matrix)

print("Original matrix:\n", matrix)
print("U:\n", U)
print("Singular values:", S)
print("V transpose:\n", Vh)

reconstructed = U @ torch.diag(S) @ Vh

print("Reconstructed matrix:\n", reconstructed)

reconstruction_error = torch.norm(matrix - reconstructed).item()
print("Reconstruction error:", reconstruction_error)

# 7. NUMERICAL GRADIENT CHECKING
print("\n7. NUMERICAL GRADIENT CHECKING")

def function(w):
    return w ** 2 + 3 * w + 2

# Analytical gradient using automatic differentiation
w = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)

loss = function(w)
loss.backward()

analytical_gradient = w.grad.item()

# Numerical gradient using central difference
epsilon = 1e-6

w_plus = torch.tensor(2.0 + epsilon, dtype=torch.float64)
w_minus = torch.tensor(2.0 - epsilon, dtype=torch.float64)

numerical_gradient = (
    function(w_plus) - function(w_minus)
) / (2 * epsilon)

print("Analytical gradient:", analytical_gradient)
print("Numerical gradient:", numerical_gradient.item())

difference = abs(
    analytical_gradient - numerical_gradient.item()
)

print("Gradient difference:", difference)

if difference < 0.0001:
    print("Gradient check PASSED")
else:
    print("Gradient check FAILED")

# 8. FINAL SUMMARY
print("\n" + "=" * 55)
print("MATHEMATICAL SANDBOX COMPLETED")
print("=" * 55)

print("Tensor creation             : DONE")
print("Broadcasting                 : DONE")
print("Inner product                : DONE")
print("Matrix multiplication        : DONE")
print("Reshaping                    : DONE")
print("Singular Value Decomposition : DONE")
print("Gradient checking            : DONE")
