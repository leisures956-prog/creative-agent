from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fastapi.testclient import TestClient

from creative_agent.api import app


def main() -> None:
    client = TestClient(app)
    health = client.get("/health")
    response = client.post(
        "/generate",
        json={
            "request": "根据参考图生成一张宣传图",
            "image_ref": "reference-cafe.png",
            "enable_recovery": True,
        },
    )
    print(json.dumps({
        "health_status": health.status_code,
        "health": health.json(),
        "generate_status": response.status_code,
        "generate": response.json(),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
