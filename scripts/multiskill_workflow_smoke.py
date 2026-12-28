from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.workflow.runner import CreativeWorkflow


def main() -> None:
    workflow = CreativeWorkflow()
    cases = [
        {
            "name": "prompt_optimization",
            "request": "帮我优化这段图片生成提示词",
        },
        {
            "name": "image_to_video",
            "request": "把这张海报做成5秒图生视频",
            "image_ref": "poster.png",
        },
    ]
    outputs = []
    for case in cases:
        payload = dict(case)
        payload.pop("name")
        result = workflow.run_with_offline_assistant(**payload)
        outputs.append({
            "case": case["name"],
            "ok": result["ok"],
            "plan": result["plan"],
            "artifact": result["artifact"],
            "skills": result["skills"],
            "trace": result["trace"],
        })
    print(json.dumps(outputs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
