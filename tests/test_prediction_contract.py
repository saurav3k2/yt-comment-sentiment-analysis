"""Offline checks using the real Flask client and a tiny fitted vectorizer."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sklearn.feature_extraction.text import TfidfVectorizer

from flask_app import app as api


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.client = api.app.test_client()
        self.vectorizer = TfidfVectorizer().fit(["good", "bad"])
        self.model = Mock()
        self.columns = ["good", "bad"]
        self.model.metadata.get_input_schema.return_value = SimpleNamespace(
            inputs=[SimpleNamespace(name=name) for name in self.columns]
        )
        self.model.predict.side_effect = lambda df: [
            1 if score > 0 else -1 for score in df["good"]
        ]
        models = patch.object(api, "load_model_and_vectorizer",
                              return_value=(self.model, self.vectorizer))
        tools = patch.object(api, "language_tools",
                             return_value=({"the"}, SimpleNamespace(lemmatize=str)))
        self.loader = models.start()
        tools.start()
        self.addCleanup(models.stop)
        self.addCleanup(tools.stop)

    def test_bad_payloads_do_not_call_the_model(self):
        for value in ([], {}, {"comments": "good"}, {"comments": []},
                      {"comments": [3]}, {"comments": [" "]}):
            with self.subTest(value=value):
                response = self.client.post("/predict", json=value)
                self.assertEqual(response.status_code, 400)
        self.loader.assert_not_called()

    def test_malformed_json(self):
        response = self.client.post("/predict", data="{", content_type="application/json")
        self.assertEqual(response.status_code, 400)

    def test_timestamp_required(self):
        response = self.client.post("/predict_with_timestamps",
                                    json={"comments": [{"text": "good"}]})
        self.assertEqual(response.status_code, 400)
        self.loader.assert_not_called()

    def test_timestamp_and_original_text_are_preserved(self):
        response = self.client.post("/predict_with_timestamps", json={
            "comments": [{"text": "The GOOD", "timestamp": "2026-04-01"}]
        })
        self.assertEqual(response.get_json(), [
            {"comment": "The GOOD", "sentiment": "1", "timestamp": "2026-04-01"}
        ])

    def test_feature_order_and_batch_boundaries(self):
        inputs = ["good", "bad"] * 129
        response = self.client.post("/predict", json={"comments": inputs})
        self.assertEqual(response.status_code, 200)
        self.assertEqual([row["sentiment"] for row in response.get_json()],
                         ["1", "-1"] * 129)
        batches = [call.args[0] for call in self.model.predict.call_args_list]
        self.assertEqual([len(batch) for batch in batches], [128, 128, 2])
        self.assertTrue(all(list(batch.columns) == self.columns for batch in batches))

    def test_mismatched_vocabulary_fails_closed(self):
        self.model.metadata.get_input_schema.return_value.inputs[0].name = "unknown"
        with self.assertLogs(api.app.logger, level="ERROR"):
            response = self.client.post("/predict", json={"comments": ["good"]})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.get_json(), {"error": "Prediction unavailable"})
        self.model.predict.assert_not_called()

    def test_short_prediction_vector_is_rejected(self):
        self.model.predict.side_effect = lambda df: []
        with self.assertLogs(api.app.logger, level="ERROR"):
            response = self.client.post("/predict", json={"comments": ["good"]})
        self.assertEqual(response.status_code, 500)


if __name__ == "__main__":
    unittest.main()
