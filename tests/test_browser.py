"""Optional end-to-end checks with a real server, browser and trained checkpoint."""

import threading
import unittest

import numpy as np
from werkzeug.serving import make_server

from app import create_app
from inference import load_weights, preprocess
from neural_network import forward, initialize_parameters
from laboratory import STAGES

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


@unittest.skipUnless(sync_playwright, 'Optional browser suite requires Playwright')
class BrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = load_weights()
        driver = sync_playwright().start()
        cls.addClassCleanup(driver.stop)
        cls.browser = driver.chromium.launch()
        cls.addClassCleanup(cls.browser.close)
        server = make_server("127.0.0.1", 0, create_app())
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{server.server_port}/"

    def setUp(self):
        self.page = self.browser.new_page(has_touch=True)
        self.addCleanup(self.page.close)
        self.page.set_default_timeout(5000)
        self.errors = []
        self.page.on("pageerror", lambda exc: self.errors.append(exc))
        self.page.goto(self.url, wait_until="networkidle")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def assert_matches_model(self):
        self.page.locator('.prediction[aria-busy="false"]').wait_for()
        # Read browser pixels independently of both the request and the response.
        ink = self.page.eval_on_selector("#ink", """c => Array.from(
            c.getContext('2d').getImageData(0,0,c.width,c.height).data
        ).filter((_,i) => i % 4 === 3)""")
        inputs = preprocess(np.asarray(ink, dtype=np.uint8).reshape(320, 320))
        hidden, probs = forward(inputs, *self.weights)
        preview = self.page.eval_on_selector("#pixels", """c => Array.from(
            c.getContext('2d').getImageData(0,0,28,28).data
        ).filter((_,i) => i % 4 === 0)""")
        np.testing.assert_array_equal(preview, np.rint(inputs[0] * 255))
        self.assertEqual(self.page.inner_text("#winner"), str(probs.argmax()))
        labels = self.page.locator("#distribution output").all_text_contents()
        self.assertEqual(len(labels), 10)
        self.assertEqual(self.page.inner_text("#confidence"), labels[probs.argmax()])
        for label, expected in zip(labels, probs[0]):
            value = float(label.strip("<>%")) / 100
            self.assertAlmostEqual(value, float(expected), delta=0.000101)
        ranked = np.argsort(-probs[0], kind='stable')
        self.assertEqual(self.page.locator("#runners b").all_text_contents(),
                         list(map(str, ranked[1:3])))
        titles = self.page.locator('#units button').evaluate_all("nodes => nodes.map(n => n.title)")
        displayed = [float(title.split(' · ')[1]) for title in titles]
        np.testing.assert_allclose(displayed, hidden[0], atol=0.000051)

    def test_examples_and_inspection(self):
        self.assert_matches_model()
        self.page.click("#expand")
        self.page.locator("dialog #graph g[tabindex]").last.hover()
        self.assertIn("Digit 9", self.page.inner_text("#inspection"))
        self.page.locator("dialog #graph g[tabindex]").last.focus()
        self.page.keyboard.press("ArrowUp")
        self.assertIn("Digit 8", self.page.inner_text("#inspection"))
        self.page.keyboard.press("Escape")
        self.page.locator("dialog").wait_for(state="hidden")
        for _ in range(9):
            with self.page.expect_response("**/api/predict"):
                self.page.click("#example")
            self.assert_matches_model()

    def test_draw_live_undo_clear_and_no_stale_result(self):
        page = self.page
        page.locator('#brush').press('ArrowRight')
        self.assertEqual(page.inner_text('#width'), '26 px')
        box = page.locator("#ink").bounding_box()
        x, y = box['x'], box['y']
        page.mouse.move(x + 170, y + 45)
        page.mouse.down()
        with page.expect_response("**/api/predict"):
            page.mouse.move(x + 130, y + 220, steps=12)
        page.mouse.up()
        page.wait_for_load_state("networkidle")
        self.assertFalse(page.is_visible("#sample"))
        self.assert_matches_model()
        first = page.inner_text("#winner")
        page.mouse.move(x + 80, y + 135)
        page.mouse.down()
        page.mouse.move(x + 220, y + 130, steps=10)
        page.mouse.up()
        self.assert_matches_model()
        page.click("#undo")
        self.assert_matches_model()
        self.assertEqual(page.inner_text("#winner"), first)

        # Keep a real prediction in flight until Clear has reset the view.
        held = []
        page.route('**/api/predict', lambda route: held.append(route))
        with page.expect_request("**/api/predict"):
            page.click("#example")
        page.click("#clear")
        held[0].continue_()
        page.wait_for_load_state("networkidle")
        self.assertEqual(page.inner_text("#winner"), "—")
        self.assertEqual(page.locator("#distribution output").all_text_contents(), ["—"] * 10)
        self.assertEqual(page.locator("#units button:enabled").count(), 0)
        self.assertTrue(page.is_disabled("#undo"))

    def test_mobile_touch_and_plots(self):
        page = self.page
        page.set_viewport_size({"width": 390, "height": 844})
        page.tap('#clear')
        box = page.locator('#ink').bounding_box()
        session = page.context.new_cdp_session(page)
        for event, offset in [('touchStart', 50), ('touchMove', 145), ('touchMove', 250),
                              ('touchEnd', None)]:
            points = [] if offset is None else [{'x': box['x'] + 150, 'y': box['y'] + offset}]
            session.send("Input.dispatchTouchEvent", {"type": event, "touchPoints": points})
        page.wait_for_function("document.querySelector('#winner').textContent !== '—'")
        self.assert_matches_model()
        self.assertTrue(page.evaluate("document.body.scrollWidth <= innerWidth"))
        page.click('nav a[href="/report"]')
        page.wait_for_load_state("networkidle")
        self.assertEqual(page.locator(".plots img").count(), 2)
        self.assertTrue(page.eval_on_selector_all(".plots img", "images => images.every(i => i.naturalWidth > 0)"))
        self.assertTrue(page.evaluate("document.body.scrollWidth <= innerWidth"))

    def test_shared_drawing_and_theme(self):
        page = self.page
        page.click("#theme")
        self.assertEqual(page.get_attribute("html", "data-theme"), "dark")
        ink = page.eval_on_selector('#ink', 'canvas => canvas.toDataURL()')
        with page.expect_response('**/api/compare') as response:
            page.click('nav a[href="/compare"]')
        payload = response.value.json()
        results = payload['models']
        self.assertEqual(set(results), {stage.key for stage in STAGES})
        x = np.asarray(payload['input'], dtype=np.float32).reshape(1, -1)
        page.locator('.model[aria-busy="false"]').first.wait_for()
        self.assertEqual(ink, page.eval_on_selector('#ink', 'canvas => canvas.toDataURL()'))
        for stage in STAGES:
            key = stage.key
            data = results[key]
            weights = load_weights(stage.checkpoint) if stage.checkpoint else initialize_parameters()
            hidden, probs = forward(x, *weights)
            panel = page.locator(f'[data-stage="{key}"]')
            self.assertEqual(panel.locator('.winner').inner_text(), str(data['digit']))
            self.assertEqual(panel.locator(".units button:enabled").count(), 128)
            self.assertEqual(panel.locator('.accuracy b').inner_text(), stage.validation)
            self.assertEqual(data['digit'], int(probs.argmax()))
            numbers = panel.locator('li output').all_text_contents()
            fractions = [float(p.strip('<>%'))/100 for p in numbers]
            np.testing.assert_allclose(fractions, probs[0], atol=0.000101)
            titles = panel.locator('.units button').evaluate_all('nodes => nodes.map(el => el.title)')
            values = [float(title.split(' · ')[1]) for title in titles]
            np.testing.assert_allclose(values, hidden[0], atol=0.000051)
            self.assertTrue(panel.locator('canvas').evaluate(
                "c => c.getContext('2d').getImageData(0,0,28,28).data.some(v => v > 0)"))
        page.go_back()
        self.assert_matches_model()
        page.go_forward()
        page.locator('.model[aria-busy="false"]').first.wait_for()
        page.click('#clear')
        self.assertEqual(page.locator('.model .winner').all_text_contents(), ['—'] * 3)
        page.reload(wait_until='networkidle')
        self.assertEqual(page.get_attribute("html", "data-theme"), "dark")
        page.click('#theme')
        self.assertEqual(page.get_attribute("html", "data-theme"), "light")
        for width in [320, 390, 768, 1024, 1440]:
            page.set_viewport_size(dict(width=width, height=900))
            self.assertTrue(page.evaluate("document.body.scrollWidth <= innerWidth"), width)
