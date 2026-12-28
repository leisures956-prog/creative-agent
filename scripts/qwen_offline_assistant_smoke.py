from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.adapters.offline_mock_model import OfflineCreativeChatModel
from creative_agent.adapters.qwen_agent_adapter import QwenAgentAdapter


def main() -> None:
    assistant = QwenAgentAdapter(llm=OfflineCreativeChatModel()).build_assistant()
    messages = [{
        "role": "user",
        "content": "请根据参考图完成一张紫蓝色赛博朋克咖啡店宣传图。",
    }]

    snapshots = []
    for response in assistant.run(messages=messages, lang="zh"):
        snapshots.append(response)
        print(json.dumps(response, ensure_ascii=False, indent=2))

    print(f"offline assistant snapshots: {len(snapshots)}")


if __name__ == "__main__":
    main()
