from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.workflow.runner import CreativeWorkflow


def main() -> None:
    workflow = CreativeWorkflow(max_retries=2)
    result = workflow.run(
        request="根据参考图设计 Neon Café 的紫蓝色赛博朋克海报",
        image_ref="reference-cafe.png",
        fail_image_first_call=True,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
