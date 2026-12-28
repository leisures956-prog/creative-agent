from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.tools.qwen_tools import build_qwen_tools, tool_names


def main() -> None:
    tools = build_qwen_tools()
    tool_map = {tool.name: tool for tool in tools}
    print("tools:", tool_names(tools))
    for tool in tools:
        print(f"{tool.name} schema:", json.dumps(tool.function, ensure_ascii=False))

    analysis = tool_map["analyze_image"].call({"image_ref": "reference-cafe.png"})
    optimized = tool_map["optimize_prompt"].call(
        {
            "prompt": "紫蓝色赛博朋克咖啡店宣传图",
            "style": "cyberpunk",
        }
    )
    artifact = tool_map["generate_image"].call(
        {
            "prompt": "紫蓝色赛博朋克咖啡店宣传图",
            "aspect_ratio": "16:9",
        }
    )
    video = tool_map["image_to_video"].call(
        {
            "image_ref": "mock-image-1.png",
            "duration_seconds": 5,
        }
    )
    print("analyze_image result:", json.dumps(analysis, ensure_ascii=False))
    print("optimize_prompt result:", json.dumps(optimized, ensure_ascii=False))
    print("generate_image result:", json.dumps(artifact, ensure_ascii=False))
    print("image_to_video result:", json.dumps(video, ensure_ascii=False))


if __name__ == "__main__":
    main()
