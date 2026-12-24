
import numpy as np
import matplotlib.pyplot as plt

from prepare_data import load_mnist
from neural_network import forward

# Load dataset
_, _, _, _, x_test, y_test = load_mnist()

# Load trained weights
with np.load("data/neurosketch_weights.npz") as model:
    W1 = model["W1"]
    b1 = model["b1"]
    W2 = model["W2"]
    b2 = model["b2"]

# Generate predictions
activations, probabilities = forward(
    x_test, W1, b1, W2, b2
)

predictions = np.argmax(probabilities, axis=1)

# Measure test accuracy
correct = predictions == y_test
test_accuracy = np.mean(correct)

print(f"Test accuracy: {test_accuracy:.2%}")
print(f"Correct predictions: {correct.sum()}")
print(f"Incorrect predictions: {(~correct).sum()}")

# Select correct and incorrect examples
rng = np.random.default_rng(42)

correct_indices = rng.choice(
    np.flatnonzero(correct), 6, replace=False
)

incorrect_indices = rng.choice(
    np.flatnonzero(~correct), 6, replace=False
)

indices = np.concatenate(
    [correct_indices, incorrect_indices]
)

# Display predictions
fig, axes = plt.subplots(
    2, 6, figsize=(14, 6),
    layout="constrained"
)

for ax, index in zip(axes.flat, indices):

    prediction = predictions[index]
    confidence = probabilities[index, prediction]

    ax.imshow(
        x_test[index].reshape(28, 28),
        cmap="gray",
        vmin=0,
        vmax=1
    )

    ax.set_title(
        f"Actual: {y_test[index]}\n"
        f"Predicted: {prediction}\n"
        f"Probability: {confidence:.1%}",
        color="green" if correct[index] else "red"
    )

    ax.axis("off")

fig.suptitle(
    f"NeuroSketch | Test Accuracy: {test_accuracy:.2%}",
    fontsize=18,
    fontweight="bold"
)

fig.savefig("docs/experiments/improved-test-predictions.png", dpi=200)
plt.show()
