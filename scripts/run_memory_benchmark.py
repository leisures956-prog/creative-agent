from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.memory import MemoryRetriever, SQLiteMemoryStore


def main() -> None:
    cases_path = PROJECT_ROOT / "data" / "benchmark" / "memory_cases.jsonl"
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    total = 0
    hits = 0

    store = SQLiteMemoryStore(":memory:")
    retriever = MemoryRetriever(store)
    for case in cases:
        retriever.remember_request(case["user_id"], case["seed"])
        retrieved = retriever.retrieve(case["user_id"], case["query"], top_k=3)
        retrieved_map = {hit.item.key: hit.item.value for hit in retrieved}
        for key, expected in case["expected"].items():
            total += 1
            if retrieved_map.get(key) == expected:
                hits += 1
    store.close()

    recall = hits / total if total else 0.0
    print(json.dumps({"cases": len(cases), "matched_preferences": hits, "total_preferences": total, "recall_at_3": recall}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
