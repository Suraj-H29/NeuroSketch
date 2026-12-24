"""Exercise both checkpoint files and the seeded initial network."""

import unittest
from unittest.mock import patch

import numpy as np

from app import create_app
from inference import load_weights, preprocess
from laboratory import STAGES
from neural_network import forward, initialize_parameters


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app().test_client()
        cls.mask = np.zeros((320, 320), np.uint8)
        cls.mask[20:244, 155:180] = 255
        cls.mask[44:70, 80:160] = 255

    def post(self, mask):
        return self.client.post('/api/compare', data=mask.tobytes(),
                                content_type='application/octet-stream')

    def test_shared_preprocessing_and_all_signals(self):
        with patch('app.preprocess', wraps=preprocess) as process:
            data = self.post(self.mask).get_json()
            process.assert_called_once()
        x = preprocess(self.mask)
        np.testing.assert_array_equal(data['input'], x[0])
        self.assertEqual(len(data['models']), 3)
        for stage in STAGES:
            weights = load_weights(stage.checkpoint) if stage.checkpoint else initialize_parameters()
            hidden, probs = forward(x, *weights)
            output = data['models'][stage.key]
            c = int(probs.argmax())
            self.assertEqual(output['digit'], c)
            np.testing.assert_allclose(output['probabilities'], probs[0], atol=1e-7)
            self.assertAlmostEqual(sum(output['probabilities']), 1, places=6)
            np.testing.assert_allclose(output['activations'], hidden[0], atol=1e-6)
            # Sum only positive hidden paths for this class.
            active = hidden[0] > 0
            derivative = weights[0][:, active] @ weights[2][active, c]
            np.testing.assert_allclose(output['saliency'], abs(derivative), atol=1e-6)

    def test_blank_and_invalid(self):
        self.assertEqual(self.post(self.mask * 0).get_json(), {'digit': None})
        self.assertEqual(self.post(self.mask[:1]).status_code, 400)
        self.assertEqual(self.client.post('/api/compare', json={}).status_code, 415)

    def test_missing_baseline(self):
        with self.assertLogs('app', level='ERROR'):
            client = create_app(baseline_path='missing.npz').test_client()
        with client:
            for name, expected in [('predict', 200), ('compare', 503)]:
                response = client.post('/api/' + name, data=self.mask.tobytes(),
                                       content_type='application/octet-stream')
                self.assertEqual(response.status_code, expected)
            self.assertIn('baseline_weights.npz', response.get_json()['error'])
