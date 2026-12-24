
import numpy as np


def load_mnist():
    # Load the dataset
    with np.load("data/mnist.npz") as data:
        x_train = data["x_train"]
        y_train = data["y_train"]
        x_test = data["x_test"]
        y_test = data["y_test"]

    # Flatten and normalize images
    x_train = x_train.reshape(-1, 784).astype(np.float32) / 255.0
    x_test = x_test.reshape(-1, 784).astype(np.float32) / 255.0

    # Randomly shuffle the training data
    indices = np.random.default_rng(42).permutation(len(x_train))

    x_train = x_train[indices]
    y_train = y_train[indices]

    # Reserve 10,000 images for validation
    x_val = x_train[50000:]
    y_val = y_train[50000:]

    x_train = x_train[:50000]
    y_train = y_train[:50000]

    return x_train, y_train, x_val, y_val, x_test, y_test


if __name__ == "__main__":
    x_train, y_train, x_val, y_val, x_test, y_test = load_mnist()

    print("Training shape:", x_train.shape)
    print("Validation shape:", x_val.shape)
    print("Testing shape:", x_test.shape)

    print("Minimum pixel value:", x_train.min())
    print("Maximum pixel value:", x_train.max())
    print("Data type:", x_train.dtype)
