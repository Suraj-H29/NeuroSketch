"""Optional replay of the original optimizer, entirely in memory.

The training script runs at import time. Execute only its function definitions
so that we can check intermediate epochs without overwriting the original run.
"""

import ast
from pathlib import Path

import numpy as np

from inference import load_weights
from laboratory import STAGES
from neural_network import forward, initialize_parameters
from prepare_data import load_mnist


def replay():
    source = Path("train_model.py")
    tree = ast.parse(source.read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    namespace = dict(np=np, forward=forward)
    exec(compile(tree, str(source), "exec"), namespace)
    X, y, validation, labels, *_ = load_mnist()
    params = initialize_parameters()
    rng = np.random.default_rng(123)
    lines = ["# Training replay", "", "Maximum absolute parameter difference against each local archive.", ""]
    for epoch in range(1, 21):
        indices = rng.permutation(len(X))
        for start in range(0, len(X), 128):
            batch = indices[start:start + 128]
            namespace['train_batch'](X[batch], y[batch], *params, 0.1)
        for stage in STAGES[1:]:
            if epoch != stage.epochs:
                continue
            reference = load_weights(stage.checkpoint)
            difference = max(float(np.max(abs(a-b))) for a, b in zip(reference, params))
            validation_predictions = forward(validation, *params)[1].argmax(1)
            accuracy = np.mean(validation_predictions == labels)
            lines.append(f"- Epoch {epoch} validation {accuracy:.2%}, max difference {difference:.9g}")
    print('\n'.join(lines))
    Path('docs/results').mkdir(exist_ok=True, parents=True)
    Path('docs/results/checkpoint-replay.md').write_text('\n'.join(lines) + '\n')


if __name__ == "__main__":
    replay()
