# Capture checks

Both browser recordings use a scripted pointer path. The app receives ordinary mouse events and computes all values during capture. The short GIF follows the landscape recording. The MP4s are silent.

| Output | Dimensions | Duration | Format |
|---|---:|---:|---|
| demo/neurosketch-digit-recognition-demo.mp4 | 1920 × 1080 | 57.16 s | H.264 |
| demo/neurosketch-instagram-reels.mp4 | 1080 × 1920 | 53.53 s | H.264 |
| [live-digit-recognition.gif](../demo/live-digit-recognition.gif) | 850 × 478 | 12.00 s | GIF |

## Browser screenshots and measured experiment figures

- [baseline-test-predictions](../experiments/baseline-test-predictions.png) · 2800 × 1200
- [baseline-training-curves](../experiments/baseline-training-curves.png) · 2400 × 1000
- [baseline-vs-improved](../experiments/baseline-vs-improved.png) · 2240 × 1248
- [canvas-recognition](../experiments/canvas-recognition.png) · 2160 × 1530
- [correct-mnist-examples](../experiments/correct-mnist-examples.png) · 2240 × 1394
- [evaluation-report](../experiments/evaluation-report.png) · 1020 × 533
- [improved-test-predictions](../experiments/improved-test-predictions.png) · 2800 × 1200
- [improved-training-curves](../experiments/improved-training-curves.png) · 2400 × 1000
- [mnist-sample-grid](../experiments/mnist-sample-grid.png) · 2000 × 1800
- [training-report](../experiments/training-report.png) · 1020 × 533
- [canvas-misclassification](../failure_cases/canvas-misclassification.png) · 2160 × 1530
- [incorrect-mnist-examples](../failure_cases/incorrect-mnist-examples.png) · 2240 × 1394
- [checkpoint-comparison](../screenshots/checkpoint-comparison.png) · 2160 × 1530
- [digit-playground](../screenshots/digit-playground.png) · 2160 × 1500
- [hidden-neuron-activations](../screenshots/hidden-neuron-activations.png) · 1989 × 465
- [mobile-checkpoint-comparison](../screenshots/mobile-checkpoint-comparison.png) · 585 × 2193
- [mobile-playground](../screenshots/mobile-playground.png) · 585 × 3489
- [model-report](../screenshots/model-report.png) · 2160 × 1967
- [network-inspector](../screenshots/network-inspector.png) · 1275 × 1155
- [pixel-saliency](../screenshots/pixel-saliency.png) · 1989 × 588
- [playground-dark](../screenshots/playground-dark.png) · 2160 × 1500

## Interpreting the examples

The live dashboard, correctly recognized canvas example, activations and saliency use real inference. The two readout close-ups isolate the original panels next to the 28 × 28 model input. The canvas failure uses the scripted six in the example library. The labeled MNIST panels sample six successes and six failures with seed 42. The percentages show the winning class score after softmax. The two groups have different sizes.

[Full test counts and limitations](verification.md) · [Reproduction steps](../reproduction.md)
