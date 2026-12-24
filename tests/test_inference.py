"""Tests use the original trained checkpoint. No training or MNIST data needed."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app import CANVAS_SIZE, create_app
from inference import load_weights, predict, preprocess
from neural_network import forward


def drawing():
    ink = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)
    ink[30:50, 70:195] = 220
    for y in range(50, 227):
        ink[y, 195 - y // 2:215 - y // 2] = 255
    return ink


class PreprocessingTests(unittest.TestCase):
    def test_empty(self):
        self.assertIsNone(preprocess(np.zeros((50, 50), dtype=np.uint8)))

    def test_crop_scale_normalize_and_preserve_aspect(self):
        ink = np.zeros((120, 120), dtype=np.uint8)
        ink[:100, 70:] = 128
        inputs = preprocess(ink)
        self.assertEqual(inputs.shape, (1, 784))
        self.assertEqual(inputs.dtype, np.float32)
        expected = np.zeros((28, 28))
        expected[4:24, 9:19] = 128 / 255
        np.testing.assert_allclose(inputs.reshape(28, 28), expected)
        np.testing.assert_allclose(preprocess(ink.T).reshape(28, 28), expected.T)

    def test_translation_invariance_and_mass_center(self):
        ink = drawing()
        x = preprocess(ink)
        np.testing.assert_array_equal(x, preprocess(np.roll(ink, (20, 35), axis=(0, 1))))
        for coord in np.indices((28, 28)):
            center = np.average(coord, weights=x.reshape(28, 28))
            self.assertLessEqual(abs(center - 13.5), 0.5)
        self.assertGreaterEqual(x.min(), 0)
        self.assertLessEqual(x.max(), 1)

    def test_one_pixel_wide_stroke(self):
        ink = np.zeros((320, 320), dtype=np.uint8)
        ink[:, -1] = 255
        self.assertEqual(np.count_nonzero(preprocess(ink)), 20)


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = load_weights()
        cls.client = create_app().test_client()

    def post(self, ink):
        return self.client.post('/api/predict', data=ink.tobytes(),
                                content_type='application/octet-stream')

    def test_api_matches_original_forward_and_probabilities(self):
        for ink in (drawing(), drawing().T, np.flipud(drawing())):
            response = self.post(ink)
            self.assertEqual(response.status_code, 200)
            data = response.get_json()
            inputs = preprocess(ink)
            hidden, probs = forward(inputs, *self.weights)
            self.assertEqual(data['digit'], int(probs.argmax()))
            np.testing.assert_array_equal(data['input'], inputs[0])
            np.testing.assert_allclose(data['probabilities'], probs[0], atol=1e-7)
            np.testing.assert_allclose(data['activations'], hidden[0], atol=1e-6)
            self.assertAlmostEqual(sum(data['probabilities']), 1.0, places=6)
            self.assertTrue(all(0 <= p <= 1 for p in data['probabilities']))

    def test_saliency_matches_finite_differences(self):
        # Double precision avoids cancellation for small differences.
        weights = tuple(w.astype(np.float64) for w in self.weights)
        x = preprocess(drawing()).astype(np.float64)
        result = predict(x, weights)

        def score(inputs):
            hidden, _ = forward(inputs, *weights)
            return (hidden @ weights[2] + weights[3])[:, result['digit']]

        step = 1e-7
        perturbations = np.eye(784) * step
        numerical = (score(x + perturbations) - score(x - perturbations)) / (2 * step)
        np.testing.assert_allclose(result['saliency'], abs(numerical), atol=1e-6)

    def test_no_prediction_on_empty_canvas(self):
        with patch('inference.forward') as run:
            self.assertEqual(self.post(np.zeros_like(drawing())).get_json(), {'digit': None})
            run.assert_not_called()

    def test_bad_payloads(self):
        self.assertEqual(self.client.post('/api/predict', json={}).status_code, 415)
        self.assertEqual(self.post(drawing()[:2]).status_code, 400)
        self.assertEqual(self.post(np.tile(drawing(), (2, 1))).status_code, 413)

    def test_checkpoint_loaded_once(self):
        with patch('app.load_weights', wraps=load_weights) as load:
            client = create_app().test_client()
            for _ in range(2):
                response = client.post('/api/predict', data=drawing().tobytes(),
                                       content_type='application/octet-stream')
                self.assertEqual(response.status_code, 200)
            load.assert_called_once()

    def test_plots_and_file_boundaries(self):
        for name in ('training_results.png', 'prediction_results.png'):
            with self.client.get('/plots/' + name) as response:
                self.assertEqual(response.mimetype, 'image/png')
        self.assertEqual(self.client.get('/plots/app.py').status_code, 404)
        self.assertEqual(self.client.get('/data/neurosketch_weights.npz').status_code, 404)


class UnavailableTests(unittest.TestCase):
    def test_missing_and_malformed_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'absent.npz'
            for payload in (None, b'bad file', b'PK\x03\x04bad zip'):
                if payload:
                    path.write_bytes(payload)
                with self.assertLogs('app', level='ERROR'):
                    client = create_app(path).test_client()
                self.assertIn(b'data/neurosketch_weights.npz', client.get('/').data)
                response = client.post('/api/predict')
                self.assertEqual(response.status_code, 503)
                self.assertIn('restart', response.get_json()['error'])


if __name__ == '__main__':
    unittest.main()
