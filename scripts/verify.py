"""Run the test suites and generate a measured report from local MNIST and browser ink."""

import csv
import hashlib
import io
import logging
from pathlib import Path
import unittest

import numpy as np
from playwright.sync_api import sync_playwright

from app import create_app
from inference import load_weights, preprocess
from laboratory import STAGES
from neural_network import forward, initialize_parameters
from prepare_data import load_mnist

OUT = Path("docs/results")
DIGITS = (7, 2, 0, 3, 4, 6, 1, 5, 8, 9)
PROFILES = [(12, 0.68, -40, 24), (24, 1, 0, 0), (36, 0.8, 40, -24)]


def synthetic(page):
    """Replay the built-in paths at known canvas widths, scales and translations."""
    for width, size, x, y in PROFILES:
        for index, label in enumerate(DIGITS):
            pixels = page.evaluate("""async ([index, width, scale, x, y]) => {
                const { examples } = await import('/static/drawing.js');
                const c = document.createElement('canvas');
                c.width = c.height = 320;
                const ctx = c.getContext('2d');
                ctx.translate(160+x, 160+y);
                ctx.scale(scale, scale);
                ctx.translate(-160, -160);
                ctx.lineWidth = width / scale;
                ctx.lineCap = ctx.lineJoin = 'round';
                ctx.stroke(new Path2D(examples[index]));
                return Array.from(ctx.getImageData(0,0,320,320).data).filter((_,i) => i%4 === 3);
            }""", [index, width, size, x, y])
            yield f"synthetic {width}px", label, np.array(pixels, np.uint8).reshape(320, 320)


def evaluate(client, cases, weights, records):
    """Use the same binary endpoint as the app. Check every class for each model."""
    errors = []
    for source, label, ink in cases:
        inputs = preprocess(ink)
        response = client.post('/api/compare', data=ink.tobytes(),
                               content_type='application/octet-stream')
        data = response.get_json()
        for stage, params in weights.items():
            model = data["models"][stage]
            hidden, probs = forward(inputs, *params)
            try:
                np.testing.assert_array_equal(data["input"], inputs[0])
                np.testing.assert_allclose(model["probabilities"], probs[0], atol=1e-7)
                np.testing.assert_allclose(model["activations"], hidden[0], atol=1e-6)
                np.testing.assert_equal(model["digit"], int(probs.argmax()))
            except AssertionError as exc:
                errors.append(f"{source} {label} {stage} {exc}")
            records.append((source, int(label), stage, model["digit"], float(max(model["probabilities"]))))
    return errors


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover('tests')
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    print(stream.getvalue(), flush=True)
    report = [
        "# NeuroSketch verification", "",
        "[Media checks](media-checks.md) · [Checkpoint replay](checkpoint-replay.md)", "",
        f"Automated suite ran {result.testsRun} tests with {len(result.failures)} failures, "
        f"{len(result.errors)} errors and {len(result.skipped)} skips.",
        "", "## Saved models and original data", "",
        "Each stage ran through the original NumPy forward pass on the full validation and test splits. "
        "Validation uses the project's seeded split of the training data.",
        "", "| Stage | Validation correct / 10,000 | Test correct / 10,000 |",
        "|---|---:|---:|",
    ]
    if not result.wasSuccessful() or result.skipped:
        (OUT / 'verification.md').write_text('\n'.join(report) + '\n\n```text\n' +
                                               stream.getvalue() + '```\n')
        raise SystemExit(1)
    train, labels, validation, y_val, test, y_test = load_mnist()
    del train, labels
    weights = {}
    for stage in STAGES:
        params = load_weights(stage.checkpoint) if stage.checkpoint else initialize_parameters()
        weights[stage.key] = params
        counts = []
        for x, y in [(validation, y_val), (test, y_test)]:
            preds = forward(x, *params)[1].argmax(1)
            n = int(np.sum(preds == y))
            counts.append(f"{n:,} ({n / len(y):.2%})")
        report.append(f"| {stage.name} | {counts[0]} | {counts[1]} |")

    cases = []
    for digit in range(10):
        for i in np.flatnonzero(y_test == digit)[:10]:
            mask = np.zeros((320, 320), dtype=np.uint8)
            mask[20:300, 20:300] = np.repeat(np.repeat((test[i].reshape(28, 28) * 255).round(), 10, 0), 10, 1)
            cases.append((f"MNIST {i}", int(y_test[i]), mask))

    from scripts.local import serve
    with serve() as url, sync_playwright() as driver:
        browser = driver.chromium.launch()
        page = browser.new_page()
        page.goto(url, wait_until='networkidle')
        cases.extend(synthetic(page))
        browser.close()
    records = []
    errors = evaluate(create_app().test_client(), cases, weights, records)
    with (OUT / 'drawing-predictions.csv').open('w', newline='') as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(['source', 'label', 'stage', 'prediction', 'winning_probability'])
        writer.writerows(records)
    report += [
        "", "## Drawing pipeline", "",
        "Each cell counts correct classifications. MNIST uses the first ten test images per digit, "
        "enlarged by nearest neighbor to 280 × 280, padded to 320 × 320 and passed through the canvas "
        "preprocessor. Synthetic inputs are Chromium Path2D strokes from the example library.",
        "", "| Source | Untrained | Baseline | Improved |", "|---|---:|---:|---:|",
    ]
    for prefix in ('MNIST', 'synthetic 12px', 'synthetic 24px', 'synthetic 36px'):
        row = [prefix]
        for key in weights:
            subset = [r for r in records if r[0].startswith(prefix) and r[2] == key]
            row.append(f"{sum(r[1] == r[3] for r in subset)}/{len(subset)}")
        report.append('| ' + ' | '.join(row) + ' |')
    report += ["", "| MNIST label | Untrained | Baseline | Improved |", "|---|---:|---:|---:|"]
    for label in range(10):
        totals = [sum(r[0].startswith('MNIST') and r[1] == label == r[3] and r[2] == stage
                      for r in records) for stage in weights]
        report.append(f"| {label} | " + ' | '.join(f'{t}/10' for t in totals) + ' |')
    report += ["", "## Misses and limitations", "",
               f"Across {len(records)} comparisons, {len(errors)} failed numerical checks against "
               "forward() for the normalized input, winning digit, probabilities and activations. "
               f"The models misclassified {sum(r[1] != r[3] for r in records)} labeled inputs. "
               "[All cases and probabilities](drawing-predictions.csv)", "",
               "Each synthetic row covers digits 0–9. Width, scale and center offset in canvas pixels "
               f"were {PROFILES}. The table below lists the actual predictions in label order.",
               "", "| Stroke | Untrained | Baseline | Improved |", "|---|---|---|---|"]
    for width, *_ in PROFILES:
        columns = [' '.join(str(r[3]) for r in sorted(records, key=lambda r:r[1])
                            if r[0] == f'synthetic {width}px' and r[2] == stage) for stage in weights]
        report.append(f"| {width} px | " + " | ".join(columns) + " |")
    report += ["", "MNIST contains human-written samples. Live input tests use automated pointer events "
               "and simulated touch in Chromium. A new human handwriting study, Safari and physical devices "
               "remain untested. Small selected samples cannot estimate general freehand accuracy. "
               "The models can confidently misclassify partial or out-of-distribution strokes. "
               "Saliency measures local score sensitivity and has a separate winning class per model.",
               "", "## Checkpoint SHA-256", ""]
    for stage in STAGES[1:]:
        report.append(f"- {stage.checkpoint.name} `{hashlib.sha256(stage.checkpoint.read_bytes()).hexdigest()}`")
    if errors:
        report.extend(errors)
    (OUT / 'verification.md').write_text('\n'.join(report) + '\n')
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    run()
