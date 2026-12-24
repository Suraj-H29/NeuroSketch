# NeuroSketch

**Draw a digit and watch a neural network classify it, one stroke at a time.** NeuroSketch is a local laboratory for exploring a handwritten digit classifier built from scratch in NumPy. The trained network recognized **9,729 of 10,000 MNIST test digits (97.29%)**.

![NeuroSketch running locally with a drawing, the live network, probabilities, normalized input, hidden activations and saliency](docs/screenshots/digit-playground.png)

[Quick start](#run-locally) · [12-second animated demo](docs/demo/live-digit-recognition.gif) · [Compare models](#what-changed-with-training) · [Test results](docs/results/verification.md) · [Release audit](docs/results/release-audit.md) · [Release notes](docs/releases/v1.0.0.md)

## Why build it?

A test accuracy figure leaves a practical question unanswered. What happens between a pen stroke and a prediction? I built NeuroSketch to work through the math of neural networks, implement backpropagation by hand, and see how training changes a model's response to the **same input**. The web interface exposes the intermediate values from the original Python implementation.

## Run locally

Use Python 3.12, Git and a modern browser. Both trained checkpoints are included in the repository. After dependency installation the lab runs on CPU, entirely on your machine. A fresh clone can classify and compare digits immediately.

**macOS or Linux**

```sh
git clone https://github.com/Suraj-H29/NeuroSketch.git
cd NeuroSketch
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

**Windows PowerShell**

```powershell
git clone https://github.com/Suraj-H29/NeuroSketch.git
Set-Location NeuroSketch
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open [the playground](http://127.0.0.1:5050/), [comparison lab](http://127.0.0.1:5050/compare) or [model report](http://127.0.0.1:5050/report). Press Ctrl+C in the terminal to stop Flask. If port 5050 is occupied, run `python -m flask --app app run --port 5051` with the environment active. On Windows, substitute `.\.venv\Scripts\python.exe` for `python` in subsequent commands.

Flask serves the interface on loopback. NumPy runs the model, Pillow prepares the ink, and Matplotlib renders the original experiment figures. The frontend uses plain HTML, CSS, JavaScript, Canvas and SVG. The [Python dependencies](requirements.txt) install with pip. The [optional browser and video tools](requirements-demo.txt) support testing and recording. The application needs neither the raw dataset nor a training run at startup.

## Follow a drawing through the network

1. **Draw** a single digit with a mouse, pen or finger. Your first stroke replaces the labeled example. Adjust the brush, undo with Ctrl+Z or ⌘Z, clear the canvas, or cycle through **Try example**. Clearing resets every model readout.
2. **Check the model input.** The browser sends only ink opacity to the local server. It crops the drawing, fits the long edge to 20 pixels, preserves aspect ratio, and centers the ink by mass in a 28 × 28 frame. The input preview shows exactly what the network receives.
3. **Inspect a prediction.** Read all ten probabilities and two alternatives. Expand the network, hover or tap a node, or use Tab and the arrow keys. The diagram groups 49 consecutive pixels or eight hidden units per node. Its curves show connectivity. The separate grid exposes all 128 activation values individually.
4. **Explore pixel saliency.** Bright pixels mark where the winning class score is most sensitive to a small change in the normalized input. The map measures local sensitivity. It cannot explain the model's reasoning.

| Network inspector | Dark theme |
|---|---|
| ![Expanded network with the connections to output digit 9 highlighted](docs/screenshots/network-inspector.png) | ![Dark playground with activation and saliency panels](docs/screenshots/playground-dark.png) |

## What changed with training?

Select **Compare models** after drawing. The canvas, brush and undo history carry over. Each model receives the same preprocessed pixels and returns its own prediction, ten probabilities, ReLU activations and absolute score gradients. The grids share one activation scale and the maps share one gradient scale. Each gradient targets that model's own winning class.

![Three stages of the same network processing one drawing, with validation results and probability distributions](docs/screenshots/checkpoint-comparison.png)

The network architecture, initial parameters, split, shuffle sequence, batch size and learning rate were fixed. The experiment varied **how many training epochs had elapsed**. Each validation and test column covers 10,000 images. The probability shown next to a digit in the app applies only to the current drawing.

| Stage | Epochs | Validation | MNIST test | Test errors |
|---|---:|---:|---:|---:|
| Seeded initialization | 0 | 9.63% | 9.22% | 9,078 |
| [Baseline checkpoint](data/baseline_weights.npz) | 5 | 94.93% | 95.06% | 494 |
| [Improved checkpoint](data/neurosketch_weights.npz) | 20 | 96.90% | **97.29%** | **271** |

Fifteen additional epochs reduced test errors by **223**, a **45.1%** reduction relative to the baseline. Test accuracy rose by **2.23 percentage points**. Both checkpoints come from one seeded training trajectory. The [training replay](docs/results/checkpoint-replay.md) reproduced every saved parameter at both epochs.

The original experiment recorded a training time of **8.65 seconds** on an Intel MacBook Pro. It used 50,000 training images, mini-batches of 128 and a learning rate of 0.1. The release audit used the saved weights. Training time varies with hardware and the NumPy build.

| Five epochs | Twenty epochs |
|---|---|
| ![Baseline training and validation loss and validation accuracy](docs/experiments/baseline-training-curves.png) | ![Improved training and validation loss and validation accuracy](docs/experiments/improved-training-curves.png) |
| [Baseline test examples](docs/experiments/baseline-test-predictions.png) | [Improved test examples](docs/experiments/improved-test-predictions.png) |

The report includes the recorded training curves and six successes alongside six mistakes. This balanced selection makes errors easy to inspect. The table above counts every test image.

![Model report with training parameters, stage accuracies, loss curves and labeled test predictions](docs/screenshots/model-report.png)

### Where recognition succeeds and fails

| Correct classifications | Misclassifications |
|---|---|
| ![Six correct test predictions with labels and softmax probabilities](docs/experiments/correct-mnist-examples.png) | ![Six incorrect test predictions including a five classified as six](docs/failure_cases/incorrect-mnist-examples.png) |

The figures use the evaluation script’s seeded sample of six from each group. They show the model’s output on the original 28 × 28 MNIST test rows. In one error the model assigned **95.66%** to a 6 for an image labeled 5.

In the live canvas, the same trained model [recognized a scripted 2](docs/experiments/canvas-recognition.png) and [misread a scripted 6 as 5](docs/failure_cases/canvas-misclassification.png). The latter assigned **51.35%** to 5. These are hand-authored vector examples processed by the browser.

[Compare both trained checkpoints on the full test split](docs/experiments/baseline-vs-improved.png) · [Hidden units](docs/screenshots/hidden-neuron-activations.png) · [Pixel gradients](docs/screenshots/pixel-saliency.png) · [All portfolio media](docs/results/media-checks.md)

## Architecture and mathematics

The classifier has **101,770 trainable parameters**. Each row of $X$ holds one digit in row-major order, scaled to $[0,1]$.

| Layer | Operation | Weights | Biases | Parameters |
|---|---|---:|---:|---:|
| Input | Flatten 28 × 28 grayscale pixels | — | — | 0 |
| Hidden | Dense + ReLU | 784 × 128 | 128 | 100,480 |
| Output | Dense + softmax | 128 × 10 | 10 | 1,290 |

The [NumPy forward pass](neural_network.py) computes hidden features $H$ and class scores $Z$. Subtracting the largest score in each row keeps the softmax exponentials bounded.

```math
H = \max(0, XW_1 + b_1), \qquad Z = HW_2 + b_2
```

```math
p_{ic} = \frac{\exp(Z_{ic} - m_i)}{\sum_{j=0}^{9}\exp(Z_{ij} - m_i)},\qquad m_i = \max_j Z_{ij}
```

For a batch of $B$ examples with one-hot targets $Y$, [training](train_model.py) minimizes mean cross-entropy. Softmax and cross-entropy give a simple output derivative. Backpropagation then gates the hidden gradient using the active ReLU units.

```math
\mathcal{L} = -\frac{1}{B}\sum_i \log p_{i,y_i},\qquad
D_2 = \frac{P-Y}{B},\qquad D_1 = (D_2 W_2^\top) \odot \mathbf{1}_{H>0}
```

The weight gradients are $X^\top D_1$ and $H^\top D_2$. Summing each layer's derivatives over the batch gives its bias gradient. Mini-batch gradient descent updates each parameter by subtracting 0.1 times its gradient. The implementation clips the probability in the logged loss to a minimum of $10^{-7}$.

For a single example and its winning class $c$, the [saliency calculation](inference.py) takes the absolute input gradient of the pre-softmax score. The ReLU derivative at zero is set to zero.

```math
S = \left| W_1 \left(\mathbf{1}_{h>0}\odot W_2[:,c]\right)\right|
```

## Engineering decisions

- **One preprocessing pass per drawing.** The Flask [comparison endpoint](app.py) passes a shared normalized array to all three stages. NumPy evaluates them sequentially on the CPU and returns all results in one response. Checkpoints load once per server process.
- **Responsive drawing.** The browser sends a 320 × 320 alpha mask. It debounces bursts, updates during continuous strokes, and discards stale responses on clear. The server processes drawings in memory.
- **Reusable readouts.** [Stage metadata](laboratory.py), [input processing](inference.py) and [browser readouts](static/readouts.js) have separate responsibilities. Future classifiers can reuse the presentation and comparison code with their own labels, shape checks and preprocessing.

| Phone playground | Phone comparison |
|---|---|
| <img src="docs/screenshots/mobile-playground.png" width="280" alt="Touch canvas, brush and live predictions in the phone layout"> | <img src="docs/screenshots/mobile-checkpoint-comparison.png" width="280" alt="All three model readouts on a phone"> |

## Automated verification

**18 tests passed with zero failures or skips** in the release check. Coverage includes preprocessing, empty input, probability normalization, all 784 gradient coordinates, checkpoint errors, browser-to-NumPy agreement, brush controls, undo, clear, simulated touch, theme switching and responsive layouts.

| Inputs through the drawing pipeline | Untrained | Baseline | Improved |
|---|---:|---:|---:|
| 100 labeled MNIST samples, ten per digit | 8/100 | 93/100 | 95/100 |
| 30 programmatically drawn samples | 3/30 | 27/30 | 28/30 |

All **390** model responses agreed with the original NumPy function. The app pipeline resizes and recenters the MNIST sample, which makes it a different measurement from the full 10,000-image test split. The synthetic cases combine stroke width, size and position. The improved model mistook a synthetic six for a five at two widths. [Measured results](docs/results/verification.md) · [Individual predictions](docs/results/drawing-predictions.csv)

Run the complete automated suite from the repository root with the environment active.

```sh
python -m pip install -r requirements-demo.txt
python -m playwright install chromium
python -m unittest discover -s tests -v
```

The [reproduction guide](docs/reproduction.md) covers the seeded split, both checkpoint files, optional training, benchmark, screenshots and Playwright recordings.

## Limitations and roadmap

The classifier chooses a single digit for every nonempty drawing, including ambiguous marks. Softmax scores can be high on incorrect inputs. MNIST represents human handwriting, while the live drawing checks use scripted strokes and simulated touch in Chromium. The measured MNIST performance describes that dataset. Freehand accuracy on new users and physical devices remains an open question.

- Collect a consented freehand evaluation set across input devices and report errors by digit.
- Measure calibration and test a rejection threshold for ambiguous or incomplete marks.
- Check Safari and physical touch devices, then extend keyboard and screen-reader testing.
- Train a separate letter classifier and integrate it through the shared comparison interface.

## Attribution and development

**Project author** — Suraj Hooda. NeuroSketch began as an experiment in implementing a neural network from first principles. The original digit model, optimizer and evaluation scripts use NumPy and Matplotlib.

**Dataset credit** — MNIST by Yann LeCun, Corinna Cortes and Christopher J. C. Burges combines handwritten digits derived from NIST datasets. The experiments used the TensorFlow-hosted Keras archive. The sample grid and prediction charts arrange and label selected images under the same dataset license. [MNIST catalog and citation](https://www.tensorflow.org/datasets/catalog/mnist) · [Dataset preview](docs/experiments/mnist-sample-grid.png) · [Dataset license · CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)

**AI assistance** — OpenAI Codex assisted with frontend design and implementation, including HTML, CSS, JavaScript, canvas controls, themes and network visualizations. It also assisted with Flask integration, comparison, saliency, browser automation, testing and documentation. The project uses the original NumPy network and saved checkpoints for every inference.
