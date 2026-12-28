from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.providers.qwen3vl import Qwen3VLImageAnalyzer
from creative_agent.tools.real_tools import Qwen3VLAnalyzeImageTool
from creative_agent.workflow.runner import CreativeWorkflow


def main() -> None:
    model_path = os.environ.get("QWEN3VL_MODEL_PATH")
    image_path = os.environ.get("IMAGE_PATH")
    if not model_path or not image_path:
        raise SystemExit(
            "Set QWEN3VL_MODEL_PATH and IMAGE_PATH before running this script."
        )

    creative_request = os.environ.get(
        "CREATIVE_REQUEST",
        "根据参考图生成一张与图片内容一致的宣传图",
    )
    enable_video = os.environ.get("ENABLE_VIDEO", "0").lower() in {
        "1", "true", "yes", "on"
    }

    workflow = CreativeWorkflow(
        max_retries=2,
        enable_prompt_optimization=True,
        enable_image_to_video=enable_video,
        image_tool=Qwen3VLAnalyzeImageTool(
            Qwen3VLImageAnalyzer(model_path=model_path)
        ),
    )
    result = workflow.run(
        request=creative_request,
        image_ref=image_path,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
