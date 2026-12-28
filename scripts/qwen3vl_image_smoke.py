from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.providers.qwen3vl import Qwen3VLImageAnalyzer


def main() -> None:
    model_path = os.environ.get("QWEN3VL_MODEL_PATH")
    image_path = os.environ.get("IMAGE_PATH")
    if not model_path or not image_path:
        raise SystemExit(
            "Set QWEN3VL_MODEL_PATH and IMAGE_PATH before running this script."
        )

    started = time.perf_counter()
    analyzer = Qwen3VLImageAnalyzer(model_path=model_path)
    analysis = analyzer.analyze(image_path)
    elapsed_ms = (time.perf_counter() - started) * 1000

    print(
        json.dumps(
            {
                "ok": True,
                "mode": "qwen3vl_transformers",
                "model_path": model_path,
                "image_path": image_path,
                "elapsed_ms": round(elapsed_ms, 2),
                "analysis": analysis,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
