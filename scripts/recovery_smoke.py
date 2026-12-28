from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.workflow.runner import CreativeWorkflow


def main() -> None:
    workflow = CreativeWorkflow(max_retries=2)
    scenarios = [
        {
            "name": "timeout_then_retry",
            "kwargs": {
                "request": "根据参考图生成一张宣传图",
                "image_ref": "reference-cafe.png",
                "fail_image_first_call": True,
            },
        },
        {
            "name": "invalid_duration_repair",
            "kwargs": {
                "request": "把海报做成5秒图生视频",
                "image_ref": "poster.png",
                "invalid_video_duration": 0,
            },
        },
        {
            "name": "prompt_tool_success",
            "kwargs": {"request": "帮我优化这段图片生成提示词"},
        },
    ]

    outputs = []
    for scenario in scenarios:
        result = workflow.run_with_recovery(**scenario["kwargs"])
        outputs.append({
            "name": scenario["name"],
            "ok": result["ok"],
            "plan": result["plan"],
            "artifact": result["artifact"],
            "state_sequence": result["recovery"]["state_sequence"],
            "tool_results": result["recovery"]["tool_results"],
        })
    print(json.dumps(outputs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
