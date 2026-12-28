from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.memory import MemoryRetriever, SQLiteMemoryStore, ShortTermMemory


def main() -> None:
    store = SQLiteMemoryStore(":memory:")
    retriever = MemoryRetriever(store, ShortTermMemory(max_messages=4))
    retriever.remember_request("demo-user", "我喜欢赛博朋克风格，主色是紫色和蓝色，比例16:9")
    context = retriever.build_context("demo-user", "帮我设计一张咖啡店海报")
    print(json.dumps(context, ensure_ascii=False, indent=2))
    print("formatted context:")
    print(retriever.format_context(context))
    store.close()


if __name__ == "__main__":
    main()
