
import numpy as np
import matplotlib.pyplot as plt

# Load MNIST dataset
with np.load("data/mnist.npz") as data:
    x_train = data["x_train"]
    y_train = data["y_train"]
    x_test = data["x_test"]
    y_test = data["y_test"]

# Display dataset information
print("Training images:", x_train.shape)
print("Training labels:", y_train.shape)
print("Testing images:", x_test.shape)
print("Testing labels:", y_test.shape)

# Select 20 random training images
indices = np.random.default_rng(42).choice(
    len(x_train), size=20, replace=False
)

# Create a grid of 4 rows and 5 columns
fig, axes = plt.subplots(4, 5, figsize=(10, 9))

# Display each image and its correct label
for ax, index in zip(axes.flat, indices):
    ax.imshow(
        x_train[index],
        cmap="gray",
        vmin=0,
        vmax=255
    )
    ax.set_title(f"Label: {y_train[index]}")
    ax.axis("off")

fig.suptitle(
    "NeuroSketch | MNIST Dataset Exploration",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=2.0)

# Save visualization
plt.savefig("docs/experiments/mnist-sample-grid.png", dpi=200)

# Display visualization
plt.show()
