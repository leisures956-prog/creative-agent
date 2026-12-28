from __future__ import annotations

import json
import sys
from pathlib import Path
import sqlite3

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.memory import MemoryRetriever, SQLiteMemoryStore
from creative_agent.workflow.runner import CreativeWorkflow


def main() -> None:
    store = SQLiteMemoryStore(":memory:")
    retriever = MemoryRetriever(store)
    workflow = CreativeWorkflow(memory_retriever=retriever)

    first = workflow.run_with_offline_assistant(
        user_id="demo-user",
        request="我喜欢赛博朋克风格，主色是紫色和蓝色，比例16:9",
    )
    second = workflow.run_with_offline_assistant(
        user_id="demo-user",
        request="帮我设计一张咖啡店宣传图",
    )

    print(json.dumps({
        "first_saved_preferences": first["memory"]["saved_preferences"],
        "second_injected_text": second["memory"]["injected_text"],
        "second_artifact": second["artifact"],
    }, ensure_ascii=False, indent=2))
    store.close()


if __name__ == "__main__":
    main()
