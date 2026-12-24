
import time
import numpy as np
import matplotlib.pyplot as plt

from prepare_data import load_mnist
from neural_network import initialize_parameters, forward


def cross_entropy(probs, labels):
    correct_probs = probs[np.arange(len(labels)), labels]
    return -np.mean(np.log(np.clip(correct_probs, 1e-7, 1.0)))


def accuracy(probs, labels):
    return np.mean(np.argmax(probs, axis=1) == labels)


def train_batch(X, y, W1, b1, W2, b2, lr):

    # Forward propagation
    A1, probs = forward(X, W1, b1, W2, b2)
    loss = cross_entropy(probs, y)

    # Backpropagation: output layer
    dZ2 = probs.copy()
    dZ2[np.arange(len(y)), y] -= 1
    dZ2 /= len(y)

    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    # Backpropagation: hidden layer
    dZ1 = (dZ2 @ W2.T) * (A1 > 0)

    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    # Gradient descent
    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2

    return loss


# Load data
x_train, y_train, x_val, y_val, x_test, y_test = load_mnist()

# Initialize neural network
W1, b1, W2, b2 = initialize_parameters()

# Training configuration
epochs = 20
batch_size = 128
learning_rate = 0.1

rng = np.random.default_rng(123)

training_losses = []
validation_losses = []
validation_accuracies = []

# Establish initial performance
_, initial_probs = forward(x_val, W1, b1, W2, b2)

validation_losses.append(cross_entropy(initial_probs, y_val))
validation_accuracies.append(accuracy(initial_probs, y_val))

print(f"Initial accuracy: {validation_accuracies[0]:.2%}")

start_time = time.perf_counter()

# Train the neural network
for epoch in range(epochs):

    indices = rng.permutation(len(x_train))
    total_loss = 0.0

    for start in range(0, len(x_train), batch_size):

        batch = indices[start:start + batch_size]

        loss = train_batch(
            x_train[batch], y_train[batch],
            W1, b1, W2, b2,
            learning_rate
        )

        total_loss += loss * len(batch)

    _, val_probs = forward(x_val, W1, b1, W2, b2)

    train_loss = total_loss / len(x_train)
    val_loss = cross_entropy(val_probs, y_val)
    val_accuracy = accuracy(val_probs, y_val)

    training_losses.append(train_loss)
    validation_losses.append(val_loss)
    validation_accuracies.append(val_accuracy)

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Training loss: {train_loss:.4f} | "
        f"Validation loss: {val_loss:.4f} | "
        f"Accuracy: {val_accuracy:.2%}"
    )

elapsed = time.perf_counter() - start_time
print(f"Training time: {elapsed:.2f} seconds")

# Save trained model
np.savez(
    "data/neurosketch_weights.npz",
    W1=W1, b1=b1, W2=W2, b2=b2
)

# Visualize learning progress
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(
    range(1, epochs + 1),
    training_losses,
    marker="o",
    label="Training loss"
)

axes[0].plot(
    range(epochs + 1),
    validation_losses,
    marker="o",
    label="Validation loss"
)

axes[0].set_title("Model Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    range(epochs + 1),
    np.array(validation_accuracies) * 100,
    marker="o",
    color="green"
)

axes[1].set_title("Validation Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy (%)")
axes[1].grid(alpha=0.3)

fig.suptitle("NeuroSketch | First Training Experiment")

plt.tight_layout()
plt.savefig("docs/experiments/improved-training-curves.png", dpi=200)
plt.show()
