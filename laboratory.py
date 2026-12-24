"""Checkpoint metadata and shared-input comparison for the digit classifier."""

from dataclasses import dataclass
from pathlib import Path

from inference import WEIGHTS, load_weights, predict
from neural_network import initialize_parameters


@dataclass(frozen=True)
class Stage:
    key: str
    name: str
    epochs: int
    validation: str
    checkpoint: Path | None


STAGES = (
    Stage("untrained", "Untrained", 0, "9.63%", None),
    Stage("baseline", "Baseline", 5, "94.93%", WEIGHTS.with_name("baseline_weights.npz")),
    Stage("improved", "Improved", 20, "96.90%", WEIGHTS),
)


def load_comparison(improved, baseline_path):
    """Keep the playground available even if the baseline is missing."""
    return {
        "untrained": initialize_parameters(),
        "baseline": load_weights(baseline_path),
        "improved": improved,
    }


def compare(inputs, models):
    results = {}
    for key, weights in models.items():
        result = predict(inputs, weights)
        result.pop("input")
        results[key] = result
    return {"input": inputs[0].tolist(), "models": results}
