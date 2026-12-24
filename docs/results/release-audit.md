# NeuroSketch v1.0.0 release audit

**Local review candidate.** The application passed the clean-install and numerical checks. The proposed Git tree contains both inference checkpoints. The two social videos remain local exports.

## Clean installation

The audit used an isolated Git index and object directory to represent the proposed files on top of `main`. A Git archive of that tree supplied the clean source directory. A new Python 3.12.5 virtual environment lived outside the export. Its only model files were [the baseline](../../data/baseline_weights.npz) and [the improved checkpoint](../../data/neurosketch_weights.npz).

| Check | Observed result |
|---|---|
| Runtime installation | Installed [requirements.txt](../../requirements.txt) in the empty environment and launched `python app.py` on 127.0.0.1 port 5050. |
| Pages and charts | Playground, comparison, report and both PNG endpoints returned HTTP 200. |
| Live inference | A mask with a single vertical stroke returned a 784-value input and a prediction through both endpoints. The comparison endpoint returned all three stages. |
| Optional installation | Installed [requirements-demo.txt](../../requirements-demo.txt) and Chromium. `pip check` reported zero dependency conflicts. |
| Unit and browser suite | 18 passed, zero failures, errors or skips, including all four browser tests. |

The launch and test suite ran with the original MNIST archive absent. The application loaded the existing arrays at startup. No training script ran during the audit.

## Measurements

A second isolated directory contained the same candidate files and the existing local MNIST archive. Running `python -m scripts.verify` reproduced the [measured report](verification.md) and [390 case records](drawing-predictions.csv) byte for byte. All normalized inputs, predictions, probability distributions and hidden values matched the reference NumPy function within the suite's tolerances.

| Stage | Validation | MNIST test | Test errors |
|---|---:|---:|---:|
| Initialization | 963 / 10,000 | 922 / 10,000 | 9,078 |
| Five epochs | 9,493 / 10,000 | 9,506 / 10,000 | 494 |
| Twenty epochs | 9,690 / 10,000 | 9,729 / 10,000 | 271 |

The improved checkpoint made 223 fewer test errors, a 45.1% relative reduction. Its accuracy increased by 2.23 percentage points. The network has 101,770 parameters. Both archives have the recorded SHA-256 hashes, the expected four array names, the expected shapes and finite float32 values.

The original experiment recorded 8.65 seconds for training. The audit checked this against the existing experiment summary. That timing and the intermediate loss curves belong to the original run. The [earlier replay](checkpoint-replay.md) recorded a maximum absolute difference of zero against both saved stages.

## Figures and documentation

- Checked the local README and documentation targets, heading anchors, relative path casing, image decoding and installation instructions. The README credits MNIST, describes model and evaluation limitations, and discloses AI assistance with the frontend and related work.
- Verified 21 PNGs and all 120 frames of the 12-second looping GIF. The five source figures moved byte for byte. The [media report](media-checks.md) includes the original sizes and layout variants.
- Repeated the browser captures and experiment figures in the temporary benchmark copy. Twenty PNGs matched pixel for pixel. The correct canvas example differed by at most one intensity level on a 0–255 scale. The labeled MNIST examples reproduced the published labels and outputs. The scripted six again produced a five with 51.35% softmax probability.
- The measured reports cover MNIST, scripted strokes and Chromium. Fresh handwriting studies, other operating systems and physical touch devices fall outside this check.

## Git review

The review included the earlier tracked project, pending changes, new files, the candidate export and locally reachable history. The assessment covered filenames, common secret patterns, credential-bearing URLs, machine paths, binary archive contents and obvious image metadata. Automated pattern checks can miss unfamiliar secrets.

- Only the two checkpoint files under `data/` enter the candidate. The raw MNIST archive, local environments, Python caches, temporary browser output, system files, video masters and both MP4s are ignored.
- The original network and split implementations match the base revision. The three experiment-script diffs only change chart destinations. Flask serves the moved plots through the existing route names.
- The proposed release uses a single source commit and an annotated `v1.0.0` tag after owner approval. The [release notes](../releases/v1.0.0.md) describe the public source package. The local export check cannot verify the eventual GitHub page or remote permissions.

[Reproduction instructions](../reproduction.md) · [Back to project](../../README.md)

## Proposed commit manifest

The candidate contains 67 files after five chart moves. The local diff against the previous main revision counts 53 additions, six edits, five renames and zero content deletions. The table includes unchanged dependencies of the application so the entire candidate is accounted for. Filenames in each directory are relative to that directory.

| Location | Count | Files |
|---|---:|---|
| Root files | 13 | `.gitignore`, `README.md`, `app.py`, `array_experiment.py`, `evaluate_model.py`, `explore_mnist.py`, `inference.py`, `laboratory.py`, `neural_network.py`, `prepare_data.py`, `requirements-demo.txt`, `requirements.txt`, `train_model.py` |
| Trained weights | 2 | `data/baseline_weights.npz`, `data/neurosketch_weights.npz` |
| docs/demo/ | 1 | `live-digit-recognition.gif` |
| docs/experiments/ | 10 | `baseline-test-predictions.png`, `baseline-training-curves.png`, `baseline-vs-improved.png`, `canvas-recognition.png`, `correct-mnist-examples.png`, `evaluation-report.png`, `improved-test-predictions.png`, `improved-training-curves.png`, `mnist-sample-grid.png`, `training-report.png` |
| docs/failure_cases/ | 2 | `canvas-misclassification.png`, `incorrect-mnist-examples.png` |
| docs/releases/ | 1 | `v1.0.0.md` |
| docs/ | 1 | `reproduction.md` |
| docs/results/ | 5 | `checkpoint-replay.md`, `drawing-predictions.csv`, `media-checks.md`, `release-audit.md`, `verification.md` |
| docs/screenshots/ | 9 | `checkpoint-comparison.png`, `digit-playground.png`, `hidden-neuron-activations.png`, `mobile-checkpoint-comparison.png`, `mobile-playground.png`, `model-report.png`, `network-inspector.png`, `pixel-saliency.png`, `playground-dark.png` |
| scripts/ | 7 | `capture.py`, `checkpoints.py`, `export.py`, `local.py`, `media_check.py`, `publication.py`, `verify.py` |
| static/ | 8 | `app.js`, `compare.js`, `drawing.js`, `mark.svg`, `network.js`, `readouts.js`, `style.css`, `theme.js` |
| templates/ | 5 | `base.html`, `comparison.html`, `icons.html`, `index.html`, `report.html` |
| tests/ | 3 | `test_browser.py`, `test_comparison.py`, `test_inference.py` |
