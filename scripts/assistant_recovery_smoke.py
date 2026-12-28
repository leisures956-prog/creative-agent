from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.workflow.runner import CreativeWorkflow


def main() -> None:
    workflow = CreativeWorkflow(max_retries=2)
    result = workflow.run_with_offline_assistant(
        request="根据参考图生成一张宣传图",
        image_ref="reference-cafe.png",
        fail_image_first_call=True,
        enable_recovery=True,
    )
    print(json.dumps({
        "ok": result["ok"],
        "plan": result["plan"],
        "artifact": result["artifact"],
        "recovery": result["recovery"],
        "trace": result["trace"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
