"""Prepare browser ink and inspect a single pass through the trained network."""

from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PIL import Image

from neural_network import forward

WEIGHTS = Path(__file__).resolve().parent / "data" / "neurosketch_weights.npz"
SHAPES = {"W1": (784, 128), "b1": (1, 128), "W2": (128, 10), "b2": (1, 10)}


def load_weights(path=WEIGHTS):
    """Validate the checkpoint once, before serving any drawings."""
    try:
        with Path(path).open("rb") as file, np.load(file, allow_pickle=False) as archive:
            weights = []
            for key, shape in SHAPES.items():
                array = archive[key]
                if (array.shape != shape or array.dtype != np.float32
                        or not np.isfinite(array).all()):
                    raise ValueError(f"Invalid {key}")
                array.flags.writeable = False
                weights.append(array)
            return tuple(weights)
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile) as exc:
        raise RuntimeError(
            f"Cannot load trained weights at {path}. Restore the original "
            f"{Path(path).name} and restart the server."
        ) from exc


def preprocess(ink):
    """Convert a uint8 ink mask (white on black) to one normalized MNIST row."""
    image = Image.fromarray(ink)
    bounds = image.getbbox()
    if bounds is None:
        return None

    digit = image.crop(bounds)
    scale = 20 / max(digit.size)
    size = tuple(max(1, round(n * scale)) for n in digit.size)
    digit = digit.resize(size, Image.Resampling.LANCZOS)

    # Align the center of mass to the pixel-grid center without clipping ink.
    pixels = np.asarray(digit)
    mass = pixels.sum()
    if not mass:
        return None
    offsets = []
    for axis, length in enumerate(size):
        center = np.average(np.arange(length), weights=pixels.sum(axis=axis))
        offsets.append(max(0, min(28 - length, round(13.5 - center))))

    frame = Image.new("L", (28, 28))
    frame.paste(digit, tuple(offsets))
    return np.asarray(frame, dtype=np.float32).reshape(1, 784) / 255.0


def predict(inputs, weights):
    """Return forward() results and absolute gradient of the winning logit."""
    hidden, probabilities = forward(inputs, *weights)
    winner = int(probabilities[0].argmax())

    # z_c = ReLU(x W1 + b1) W2[:, c] + b2[c]. Use derivative 0 at ReLU's kink.
    w1, _, w2, _ = weights
    gradient = w1 @ ((hidden[0] > 0) * w2[:, winner])
    return {
        "digit": winner,
        "probabilities": probabilities[0].tolist(),
        "activations": hidden[0].tolist(),
        "input": inputs[0].tolist(),
        "saliency": np.abs(gradient).tolist(),
    }
