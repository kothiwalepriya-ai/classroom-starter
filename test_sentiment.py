"""Contract tests without downloading or executing a transformer."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from fastapi.testclient import TestClient
from main import app


class SentimentTests(unittest.TestCase):
    def test_success(self):
        with patch("main.analyse_feedback", return_value={"sentiment": "POSITIVE", "score": 0.98}) as infer:
            response = TestClient(app).post("/sentiment", json={"text": "  Great service!  "})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"sentiment": "POSITIVE", "score": 0.98})
            infer.assert_called_once_with("Great service!")

    def test_validation(self):
        with patch("main.analyse_feedback") as infer:
            for payload in ({}, {"text": ""}, {"text": "   "}, {"text": 123}, {"text": "a" * 1001}, {"text": "ok", "extra": True}):
                self.assertEqual(TestClient(app).post("/sentiment", json=payload).status_code, 422)
            infer.assert_not_called()

    def test_unavailable(self):
        churn = Mock(classes_=[0, 1])
        churn.predict_proba.return_value = np.array([[0.25, 0.75]])
        with patch("main.joblib.load", return_value=churn), patch(
            "main.analyse_feedback", side_effect=ImportError("transformers")
        ), TestClient(app) as client:
            self.assertEqual(client.post("/sentiment", json={"text": "Good"}).status_code, 503)
            self.assertEqual(client.get("/health").json(), {"status": "ok"})
            response = client.post("/predict", json={
                "tenure": 2, "MonthlyCharges": 70.5, "TotalCharges": 141.0,
                "Contract": "Month-to-month",
            })
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"prediction": "Yes", "churn_probability": 0.75})


if __name__ == "__main__":
    unittest.main()
