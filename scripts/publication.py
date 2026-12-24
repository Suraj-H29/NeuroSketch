"""Capture model readouts, then render measured comparisons and MNIST examples."""

from pathlib import Path

import numpy as np
from jinja2 import Template

from inference import load_weights
from laboratory import STAGES
from neural_network import forward
from prepare_data import load_mnist
from scripts.verify import DIGITS

DOCS = Path("docs")
SHOTS = DOCS / "screenshots"
LAB = DOCS / "experiments"
MISSES = DOCS / "failure_cases"

# Print layout for individual live panels. Keep the live canvas backing stores,
# readouts and app rendering code intact at capture time.
ISOLATE = """
header,footer,.intro,.dashboard > .card {display:none}
.dashboard {display:grid;grid-template-columns:1fr 1.35fr;gap:20px}
.dashboard > .card.input, .dashboard > .card.FEATURE {display:flex}
.dashboard .detail {min-height:300px;grid-area:auto}
.dashboard .heading {height:72px}
.dashboard .heading h2 {font-size:21px}
.dashboard .split p {font-size:16px}
.dashboard .ends,.dashboard .legend {font-size:14px}
.dashboard .legend {margin-top:21px}
.dashboard .units {gap:5px}
"""


def next_example(page):
    """Drive the regular example button and wait for its own network response."""
    with page.expect_response("**/api/predict") as response:
        page.click("#example")
    data = response.value.json()
    page.locator('.primary[aria-busy="false"]').wait_for()
    assert page.inner_text('#winner') == str(data['digit'])
    page.wait_for_timeout(350)
    return data


def readouts(browser, url):
    page = browser.new_page(viewport={'width': 1440, 'height': 1020}, device_scale_factor=1.5)
    page.goto(url, wait_until="networkidle")
    drawing = next_example(page)
    # Independently check the response before saving the real browser panels.
    w = load_weights()
    x = np.array(drawing['input'], dtype=np.float32)[None, :]
    hidden, probs = forward(x, *w)
    c = int(probs.argmax())
    assert c == drawing['digit']
    np.testing.assert_allclose(hidden[0], drawing['activations'], atol=1e-6)
    np.testing.assert_allclose(probs[0], drawing['probabilities'], atol=1e-7)
    gradient = w[0] @ ((hidden[0] > 0) * w[2][:, c])
    np.testing.assert_allclose(abs(gradient), drawing['saliency'], atol=1e-6)

    page.mouse.move(4, 4)
    page.screenshot(path=LAB / 'canvas-recognition.png', full_page=True)
    # Reflow and crop the app's own widgets. Preserve the input beside both maps.
    for selector, name in [('hidden', 'hidden-neuron-activations'), ('sensitivity', 'pixel-saliency')]:
        style = page.add_style_tag(content=ISOLATE.replace("FEATURE", selector))
        page.locator('.dashboard').screenshot(path=SHOTS / f'{name}.png')
        style.evaluate('el => el.remove()')

    page.click('nav a[href="/compare"]')
    page.locator('.model[aria-busy="false"]').first.wait_for()
    page.wait_for_timeout(400)
    page.screenshot(path=SHOTS / 'checkpoint-comparison.png', full_page=True)
    page.click('nav a[href="/"]')
    page.locator('.primary[aria-busy="false"]').wait_for()
    # A missing or unexpectedly correct classification should fail the
    # screenshot selection explicitly instead of publishing a stale label.
    misses = []
    for expected in DIGITS[2:]:
        data = next_example(page)
        if expected != data['digit']:
            misses.append((expected, data['digit'], data['probabilities'][data['digit']]))
            if len(misses) == 1:
                page.screenshot(path=MISSES / 'canvas-misclassification.png', full_page=True)
    if not misses:
        raise ValueError("Review the full canvas example set before selecting a failure.")
    print("Observed canvas errors (expected, predicted, probability)", misses)
    page.goto(url+'report', wait_until="networkidle")
    page.set_viewport_size({'width': 1580, 'height': 1250})
    page.wait_for_function("Array.from(document.querySelectorAll('.plots img')).every(i => i.naturalWidth)")
    for i, name in enumerate(['training-report', 'evaluation-report']):
        page.locator('.plots .card').nth(i).screenshot(path=LAB / f'{name}.png')
    page.close()


# The derived figures are separate from the live application screenshots.
# Render with the same font, color tokens and layout vocabulary as the report.
FIGURE = Template("""
<!doctype html><html lang="en"><meta charset="utf-8">
<style>
{{ css }}
body {margin:0}
main {width:100%;margin:auto;padding:36px 46px;background:var(--paper)}
.titlebar, .caption, .pair, .row, .numbers {display:flex;align-items:center;justify-content:space-between}
.titlebar {padding-bottom:20px;border-bottom:1px solid var(--line)}
.signature {display:flex;align-items:center;gap:10px;font-size:20px;letter-spacing:-1px}
.eyebrow, .caption, .meta {font:12px var(--mono);color:var(--muted)}
.eyebrow {text-transform:uppercase;letter-spacing:.1em}
h1 {font:normal 43px/1.12 var(--serif);margin:24px 0 9px}
.sub {font-size:16px;color:var(--muted);margin-bottom:25px}
.cases {display:grid;grid-template-columns:repeat(3,1fr);gap:13px}
article {border:1px solid var(--line);border-radius:10px;padding:16px;background:var(--card)}
.pair {gap:17px;justify-content:start}
canvas {width:110px;height:110px;image-rendering:pixelated;border-radius:6px}
.text {flex:1}
.row {font-size:14px;line-height:1.6}
.row b {font:500 23px var(--mono)}
.accent {color:{{ color }}}
.caption {margin-top:18px;padding:14px 0 0;border-top:1px solid var(--line)}
.micro {font:12px var(--mono);margin-top:8px;color:var(--muted)}
.progress {height:5px;width:100%;background:var(--track);border-radius:3px;margin-top:6px}
.progress i {display:block;height:100%;border-radius:inherit;background:{{ color }}}
.track {position:relative;height:24px;background:var(--track);border-radius:3px;overflow:hidden}
.track i {display:block;height:100%;background:var(--teal)}
.track i.test {background:var(--orange)}
.metrics {display:grid;grid-template-columns:1fr 1fr;gap:16px}
.metrics article {padding:26px}
.metrics h2 {font-size:27px;letter-spacing:-.04em;margin-bottom:22px;display:block}
.numbers {font-size:16px;margin:20px 0 8px;color:var(--muted)}
.numbers b {color:var(--ink);font:21px var(--mono)}
.bottom {color:var(--teal);margin-top:28px;border-top:1px solid var(--line);padding-top:18px;font-size:18px;font-weight:550}
</style>
<main>
<div class="titlebar"><div class="signature">{{ mark }}<b>NeuroSketch</b></div>
<span class="eyebrow">MNIST &nbsp; / &nbsp; {{ section }}</span></div>
<h1>{{ title }}</h1>
<div class="sub">{{ subtitle }}</div>
{% if cases %}
<div class="cases">{% for index,label,winner,score in cases %}
<article>
  <div class="pair">
    <canvas width="28" height="28"></canvas>
    <div class="text">
      <div class="row">Label <b>{{ label }}</b></div>
      <div class="row accent">Predicted <b>{{ winner }}</b></div>
      <div class="progress"><i style="width:{{ score * 100 }}%"></i></div>
    </div>
  </div>
  <div class="caption"><span>Test #{{ index }}</span><span>{{ '>99.99%' if score < 1 and score >= 0.99995 else '%.2f%%'|format(score*100) }} for {{ winner }}</span></div>
</article>
{% endfor %}</div>
{% else %}
<div class="metrics">
{% for model in models %}
<article><h2>{{ model.name }} · {{ model.epochs }} epochs</h2>
{% for label, value in [('Validation', model.validation), ('Test', model.test)] %}
<div class="numbers">{{ label }} accuracy <b>{{ '%.2f'|format(value*100) }}%</b></div>
<div class="track"><i class="{{ label|lower }}" style="width:{{ value*100 }}%"></i></div>
{% endfor %}
<div class="bottom">{{ '{:,}'.format(model.errors) }} test errors</div></article>
{% endfor %}
</div>
{% endif %}
<div class="caption"><span>{{ note }}</span><span>{{ footer }}</span></div>
</main></html>
""")


def experiments(browser):
    """Use the untouched MNIST split and original forward pass for all labels."""
    LAB.mkdir(parents=True, exist_ok=True)
    MISSES.mkdir(parents=True, exist_ok=True)
    train, labels, val, y_val, test, y_test = load_mnist()
    del train, labels
    page = browser.new_page(viewport={'width': 1120, 'height': 920}, device_scale_factor=2)
    style = Path("static/style.css").read_text()
    logo = Path("static/mark.svg").read_text().replace('<svg ', '<svg width="31" height="31" ', 1)

    def figure(path, **fields):
        page.set_content(FIGURE.render(css=style, mark=logo, **fields))
        if fields.get('cases'):
            pixels = [(test[row] * 255).round().astype('uint8').tolist()
                      for row, *_ in fields['cases']]
            page.evaluate("""samples => document.querySelectorAll('canvas').forEach((c,i) => {
                const ctx = c.getContext('2d'), im = ctx.createImageData(28,28);
                samples[i].forEach((v,k) => im.data.set([v,v,v,255],k*4));
                ctx.putImageData(im,0,0);
            })""", pixels)
        page.locator("main").screenshot(path=path)

    stages = []
    for stage in STAGES[1:]:
        weights = load_weights(stage.checkpoint)
        validation = float((forward(val, *weights)[1].argmax(1) == y_val).mean())
        probs = forward(test, *weights)[1]
        predictions = probs.argmax(1)
        matches = predictions == y_test
        stages.append(dict(name=stage.name, epochs=stage.epochs, validation=validation,
                           test=float(matches.mean()), errors=int((~matches).sum())))
    baseline, improved = stages
    figure(LAB / 'baseline-vs-improved.png', models=stages, color='var(--teal)',
           title='How much did 15 more epochs help?', section='Training duration',
           subtitle='Same initialization, 50,000 training images, batch size 128 and learning rate 0.1.',
           note=f"{baseline['errors'] - improved['errors']} fewer errors on the same test set",
           footer=f'{len(y_val):,} validation  /  {len(y_test):,} test images')

    # Match the exact example selection order in evaluate_model.py.
    generator = np.random.default_rng(42)
    for success in (True, False):
        indices = generator.choice(np.flatnonzero(matches == success), 6, replace=False)
        samples = [(int(i), int(y_test[i]), int(predictions[i]), float(probs[i, predictions[i]]))
                   for i in indices]
        assert all((truth == guess) == success for _, truth, guess, _ in samples)
        path = LAB / 'correct-mnist-examples.png' if success else MISSES / 'incorrect-mnist-examples.png'
        figure(path, cases=samples, section='Test set  /  20 epochs',
               title='Correctly recognized digits' if success else 'Misclassified digits',
               color='var(--teal)' if success else 'var(--orange)',
               subtitle='The percentage is the softmax probability assigned to the predicted digit.',
               note=f"Six of {int((matches == success).sum()):,} {'correct' if success else 'incorrect'} predictions",
               footer='MNIST test indices · Seed 42')
        print(path, samples, flush=True)
    page.close()
