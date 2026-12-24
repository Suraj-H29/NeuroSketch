
import numpy as np


def initialize_parameters():
    rng = np.random.default_rng(42)

    # Input layer to hidden layer
    W1 = rng.standard_normal(
        (784, 128), dtype=np.float32
    ) * np.sqrt(np.float32(2.0 / 784))

    b1 = np.zeros((1, 128), dtype=np.float32)

    # Hidden layer to output layer
    W2 = rng.standard_normal(
        (128, 10), dtype=np.float32
    ) * np.sqrt(np.float32(1.0 / 128))

    b2 = np.zeros((1, 10), dtype=np.float32)

    return W1, b1, W2, b2


def relu(z):
    return np.maximum(0, z)


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)

    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def forward(X, W1, b1, W2, b2):

    # Calculate hidden layer activations
    Z1 = X @ W1 + b1
    A1 = relu(Z1)

    # Calculate output layer scores
    Z2 = A1 @ W2 + b2

    # Convert scores into probabilities
    probabilities = softmax(Z2)

    return A1, probabilities


if __name__ == "__main__":
    from prepare_data import load_mnist

    x_train, y_train, x_val, y_val, x_test, y_test = load_mnist()

    W1, b1, W2, b2 = initialize_parameters()

    # Make predictions on five training images
    activations, probabilities = forward(
        x_train[:5], W1, b1, W2, b2
    )

    predictions = np.argmax(probabilities, axis=1)

    print("Weight matrix 1:", W1.shape)
    print("Weight matrix 2:", W2.shape)
    print("Hidden layer:", activations.shape)
    print("Output layer:", probabilities.shape)

    print("Predictions:", predictions)
    print("Correct labels:", y_train[:5])
    print("Probability sums:", probabilities.sum(axis=1))
