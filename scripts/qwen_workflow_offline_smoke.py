from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.workflow.runner import CreativeWorkflow


def main() -> None:
    result = CreativeWorkflow().run_with_offline_assistant(
        request="根据参考图生成一张紫蓝色赛博朋克咖啡店宣传图",
        image_ref="reference-cafe.png",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
