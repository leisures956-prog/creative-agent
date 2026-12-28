from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


FASTAPI_AVAILABLE = importlib.util.find_spec("fastapi") is not None
PYDANTIC_AVAILABLE = importlib.util.find_spec("pydantic") is not None


@unittest.skipUnless(FASTAPI_AVAILABLE and PYDANTIC_AVAILABLE, "FastAPI or Pydantic is not installed")
class ApiTest(unittest.TestCase):
    def test_health_and_generate_endpoints(self):
        from fastapi.testclient import TestClient

        from creative_agent.api import app

        client = TestClient(app)
        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["ok"])

        response = client.post(
            "/generate",
            json={"request": "帮我优化这段图片生成提示词"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])
        self.assertEqual(response.json()["result"]["plan"], ["optimize_prompt"])


if __name__ == "__main__":
    unittest.main()
