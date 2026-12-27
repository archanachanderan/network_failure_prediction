"""Smoke and validation tests. Run with: python -m unittest discover -s tests"""
import unittest
import app as application

VALID = {
    "device_type": "router", "cpu_utilization": 72, "memory_utilization": 68,
    "temperature": 61, "packet_error_rate": 1.2, "interface_status": "up",
    "response_time_ms": 110, "uptime_hours": 240
}

class NetworkFailureAppTests(unittest.TestCase):
    def setUp(self):
        self.client = application.app.test_client()

    def test_health_endpoint(self):
        response = self.client.get('/api/health')
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()['model_loaded'])

    def test_model_registry_endpoint(self):
        response = self.client.get('/api/models')
        self.assertEqual(response.status_code, 200)
        self.assertGreaterEqual(len(response.get_json()['models']), 4)

    def test_valid_prediction(self):
        response = self.client.post('/api/predict', json=VALID)
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertIn(body['prediction'], [0, 1])
        self.assertGreaterEqual(body['risk_percent'], 0)
        self.assertLessEqual(body['risk_percent'], 100)

    def test_model_selection(self):
        selected = next(iter(application.model_registry))
        payload = dict(VALID, model=selected)
        response = self.client.post('/api/predict', json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()['model'], selected)

    def test_missing_fields_rejected(self):
        response = self.client.post('/api/predict', json={"device_type": "router"})
        self.assertEqual(response.status_code, 400)

    def test_out_of_range_value_rejected(self):
        payload = dict(VALID, cpu_utilization=101)
        response = self.client.post('/api/predict', json=payload)
        self.assertEqual(response.status_code, 400)

    def test_unknown_model_rejected(self):
        response = self.client.post('/api/predict', json=dict(VALID, model="Unknown Model"))
        self.assertEqual(response.status_code, 400)

    def test_live_monitor_endpoint(self):
        sample = {
            "device_type": "server", "cpu_utilization": 15.0, "memory_utilization": 40.0,
            "temperature": 45.0, "packet_error_rate": 0.0, "interface_status": "up",
            "response_time_ms": 25.0, "uptime_hours": 100.0, "device_id": "test-host",
            "network_interface": "test0", "temperature_source": "test sensor",
            "latency_target": "127.0.0.1", "source": "live host-computer telemetry"
        }
        from unittest.mock import patch
        with patch.object(application, "collect_live_telemetry", return_value=sample):
            response = self.client.get('/api/monitor/next')
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body['device_id'], 'test-host')
        self.assertEqual(body['source'], 'live host-computer telemetry')
        self.assertIsNone(body['actual_label'])

if __name__ == '__main__':
    unittest.main()
