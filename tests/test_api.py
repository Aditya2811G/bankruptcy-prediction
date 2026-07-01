import unittest
import os
import sys
from fastapi.testclient import TestClient

# Ensure project root is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.main import app

class TestFastAPIService(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        # Should return status as healthy or warning (if model not run yet)
        self.assertIn(response.json()["status"], ["healthy", "warning"])

    def test_prediction_schema_validation(self):
        # Sending empty payload should return 422 Unprocessable Entity
        response = self.client.post("/predict", json={})
        self.assertEqual(response.status_code, 422)

    def test_batch_prediction_schema_validation(self):
        # Invalid payload
        response = self.client.post("/predict_batch", json={"instances": []})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["predictions"]), 0)

if __name__ == "__main__":
    unittest.main()
