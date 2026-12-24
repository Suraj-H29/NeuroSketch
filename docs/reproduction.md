# Reproduce the experiment

Start in the repository root with the Python 3.12 environment from the [installation guide](../README.md#run-locally) active.

## Run with the supplied weights

A clean checkout contains two small NumPy archives. Each stores float32 arrays with shapes `W1 (784, 128)`, `b1 (1, 128)`, `W2 (128, 10)` and `b2 (1, 10)`. The [verification report](results/verification.md) records their SHA-256 hashes.

| Epoch | Source | How it was produced |
|---|---|---|
| 0 | [neural_network.py](../neural_network.py) | Seed 42 initializes both weight matrices from scaled standard normal draws and sets biases to zero. |
| 5 | [Baseline](../data/baseline_weights.npz) | Five passes over the training subset with the original mini-batch optimizer. |
| 20 | [Improved](../data/neurosketch_weights.npz) | The same procedure continues through epoch 20. The training script writes this final snapshot. |

To run the numerical and Flask tests using just the checkpoints, start with the runtime dependencies.

```sh
python -m unittest discover -s tests -p 'test_inference.py' -v
python -m unittest discover -s tests -p 'test_comparison.py' -v
```

Add the tools from [requirements-demo.txt](../requirements-demo.txt) to run browser tests, generate the measurement report or capture the lab. The browser tests start a loopback server on a free port.

```sh
python -m pip install -r requirements-demo.txt
python -m playwright install chromium
python -m pip check
python -m unittest discover -s tests -v
```

If Playwright is missing, unittest marks the four browser cases as skipped. The full verification workflow requires every case to run.

## Optional local MNIST data

Benchmarking and training use the [Keras MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz). The training file contains the four keys `x_train`, `y_train`, `x_test`, `y_test`. The following optional setup downloads that file into the ignored data directory. Skip this step if the dataset is already available.

```sh
curl --fail --location --output data/mnist.npz https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
```

To check the downloaded file using Python, compare the following result with the SHA-256 published in the Keras loader.

```sh
python -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('data/mnist.npz').read_bytes()).hexdigest())"
```

The [Keras loader](https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py) documents the download source and checksum. The repository includes a [sample grid](experiments/mnist-sample-grid.png) from the dataset exploration. MNIST by Yann LeCun and Corinna Cortes is available under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The grid and evaluation panels arrange selected samples and add annotation. Those illustrations carry the same dataset license.

## Controlled checkpoint replay

[prepare_data.py](../prepare_data.py) scales intensities by 255, shuffles the original 60,000 training rows with seed 42 and reserves the final 10,000 as validation. The separate 10,000 MNIST test rows are evaluated after training. The optimizer permutes training indices with seed 123, uses batches of 128 including the final short batch, and applies a constant step size of 0.1.

```sh
python -m scripts.checkpoints
python -m scripts.verify
```

- [Checkpoint replay](../scripts/checkpoints.py) extracts the function definitions from the original training script. The script has training and file output at module scope, so this lets the replay call the same batch update while keeping parameters in memory. It compares all four tensors at epochs 5 and 20 and saves the [maximum absolute differences](results/checkpoint-replay.md). NumPy builds and hardware can affect floating-point reproducibility.
- [Verification](../scripts/verify.py) runs all tests, measures validation and test accuracy on the original splits, and checks the shared drawing endpoint on 130 masks. It writes a [case-level CSV](results/drawing-predictions.csv) and a [measured report](results/verification.md). A failed assertion or skipped suite causes a nonzero exit. An incorrect classification with matching NumPy outputs counts as a model miss.
- The baseline and improved stages share the same visual scales for comparison. The production report describes the recorded experiment. Replacing weights with different training runs requires updating the report and checkpoint metadata together.

To regenerate the improved model or evaluation figures, use a separate working copy with the raw archive. These original commands overwrite `data/neurosketch_weights.npz` and the corresponding improved charts. The training script writes only the final epoch. The replay above checks both saved stages.

```sh
python explore_mnist.py
python train_model.py
python evaluate_model.py
```

## Browser captures

Run the steps locally after installing the optional tools. Each recording uses the real Flask app, Chromium and a scripted pointer gesture. The visible cursor marker follows browser pointer events. The portrait recorder scales CSS breakpoints and viewport units with 2× zoom to capture the responsive layout at 1080 × 1920. All readouts come from the active network.

```sh
python -m scripts.capture screens
python -m scripts.capture experiments
python -m scripts.capture landscape portrait
python -m scripts.export
python -m scripts.media_check
```

The `screens` task uses the regular Flask routes. It saves the [dashboard screenshots](screenshots/), individual training and evaluation panels, and a correct and a misclassified synthetic drawing. It temporarily isolates the actual input and inspection panels for the activation and gradient close-ups. It checks the live arrays against NumPy before capture. The app's supplied example paths are scripted inputs.

The `experiments` task requires the optional local MNIST archive. It evaluates both checkpoints using the original forward pass on the complete validation and test sets. The [comparison](experiments/baseline-vs-improved.png) and the two labeled case sheets use these measured results. The sample selection matches `evaluate_model.py` with seed 42 and zero-based indices. Six [successes](experiments/correct-mnist-examples.png) and six [errors](failure_cases/incorrect-mnist-examples.png) come from separate pools. The [canvas failure](failure_cases/canvas-misclassification.png) comes from the separate vector example set.

Playwright writes local WebM masters to `artifacts/raw/`. FFmpeg exports the landscape MP4 and the 30 fps vertical Instagram MP4 to `docs/demo/`, along with the [looping preview](demo/live-digit-recognition.gif). The export uses system FFmpeg or the executable distributed with imageio-ffmpeg. Run the media check after exporting. It decodes both videos, checks dimensions and duration, verifies GIF looping, and reads every published PNG. [Measured sizes and paths](results/media-checks.md)

Repeat captures replace matching exports. The MP4s and original WebM recordings stay ignored by Git. The animated GIF and PNGs are available for review.
