# NeuroSketch verification

[Media checks](media-checks.md) · [Checkpoint replay](checkpoint-replay.md)

Automated suite ran 18 tests with 0 failures, 0 errors and 0 skips.

## Saved models and original data

Each stage ran through the original NumPy forward pass on the full validation and test splits. Validation uses the project's seeded split of the training data.

| Stage | Validation correct / 10,000 | Test correct / 10,000 |
|---|---:|---:|
| Untrained | 963 (9.63%) | 922 (9.22%) |
| Baseline | 9,493 (94.93%) | 9,506 (95.06%) |
| Improved | 9,690 (96.90%) | 9,729 (97.29%) |

## Drawing pipeline

Each cell counts correct classifications. MNIST uses the first ten test images per digit, enlarged by nearest neighbor to 280 × 280, padded to 320 × 320 and passed through the canvas preprocessor. Synthetic inputs are Chromium Path2D strokes from the example library.

| Source | Untrained | Baseline | Improved |
|---|---:|---:|---:|
| MNIST | 8/100 | 93/100 | 95/100 |
| synthetic 12px | 1/10 | 9/10 | 9/10 |
| synthetic 24px | 1/10 | 9/10 | 9/10 |
| synthetic 36px | 1/10 | 9/10 | 10/10 |

| MNIST label | Untrained | Baseline | Improved |
|---|---:|---:|---:|
| 0 | 0/10 | 10/10 | 10/10 |
| 1 | 0/10 | 10/10 | 10/10 |
| 2 | 0/10 | 10/10 | 10/10 |
| 3 | 0/10 | 10/10 | 10/10 |
| 4 | 0/10 | 10/10 | 10/10 |
| 5 | 4/10 | 9/10 | 9/10 |
| 6 | 3/10 | 8/10 | 9/10 |
| 7 | 0/10 | 10/10 | 10/10 |
| 8 | 1/10 | 9/10 | 9/10 |
| 9 | 0/10 | 7/10 | 8/10 |

## Misses and limitations

Across 390 comparisons, 0 failed numerical checks against forward() for the normalized input, winning digit, probabilities and activations. The models misclassified 136 labeled inputs. [All cases and probabilities](drawing-predictions.csv)

Each synthetic row covers digits 0–9. Width, scale and center offset in canvas pixels were [(12, 0.68, -40, 24), (24, 1, 0, 0), (36, 0.8, 40, -24)]. The table below lists the actual predictions in label order.

| Stroke | Untrained | Baseline | Improved |
|---|---|---|---|
| 12 px | 5 5 5 6 5 5 5 5 6 5 | 0 1 2 3 4 5 5 7 8 9 | 0 1 2 3 4 5 5 7 8 9 |
| 24 px | 5 5 5 5 5 5 5 5 5 5 | 0 1 2 3 4 5 5 7 8 9 | 0 1 2 3 4 5 5 7 8 9 |
| 36 px | 5 5 5 5 5 5 5 5 5 5 | 0 8 2 3 4 5 6 7 8 9 | 0 1 2 3 4 5 6 7 8 9 |

MNIST contains human-written samples. Live input tests use automated pointer events and simulated touch in Chromium. A new human handwriting study, Safari and physical devices remain untested. Small selected samples cannot estimate general freehand accuracy. The models can confidently misclassify partial or out-of-distribution strokes. Saliency measures local score sensitivity and has a separate winning class per model.

## Checkpoint SHA-256

- baseline_weights.npz `769ca075db290a72b71475b2faa09ecb82710989fe536e543e77e66aeb7f9cc7`
- neurosketch_weights.npz `5aa573e1ea3de019792ed0c5b29118413d0b69ae00e57952a96a55ead0971540`
