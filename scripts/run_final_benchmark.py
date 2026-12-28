from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.memory import MemoryRetriever, SQLiteMemoryStore
from creative_agent.skills import SkillRouter
from creative_agent.workflow.runner import CreativeWorkflow


def macro_f1(cases: list[dict], router: SkillRouter) -> float:
    labels = sorted({case["expected"] for case in cases})
    values = {label: {"tp": 0, "fp": 0, "fn": 0} for label in labels}
    for case in cases:
        predicted = router.route(case["query"], top_k=1)
        label = predicted[0].skill.name if predicted else None
        expected = case["expected"]
        for candidate in labels:
            if candidate == expected and label == candidate:
                values[candidate]["tp"] += 1
            elif candidate != expected and label == candidate:
                values[candidate]["fp"] += 1
            elif candidate == expected and label != candidate:
                values[candidate]["fn"] += 1
    f1_values = []
    for item in values.values():
        precision_den = item["tp"] + item["fp"]
        recall_den = item["tp"] + item["fn"]
        precision = item["tp"] / precision_den if precision_den else 0.0
        recall = item["tp"] / recall_den if recall_den else 0.0
        f1_values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(f1_values) / len(f1_values) if f1_values else 0.0


def main() -> None:
    cases_path = PROJECT_ROOT / "data" / "benchmark" / "final_skill_cases.jsonl"
    cases = [
        json.loads(line)
        for line in cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    router = SkillRouter()
    top1 = sum(
        bool(router.route(case["query"], top_k=1))
        and router.route(case["query"], top_k=1)[0].skill.name == case["expected"]
        for case in cases
    )
    top3 = sum(
        case["expected"] in [match.skill.name for match in router.route(case["query"], top_k=3)]
        for case in cases
    )

    workflow = CreativeWorkflow()
    completed = sum(
        workflow.run_with_recovery(case["query"])["ok"]
        for case in cases
    )

    store = SQLiteMemoryStore(":memory:")
    retriever = MemoryRetriever(store)
    saved = retriever.remember_request("benchmark-user", "我偏好紫蓝色赛博朋克风格")
    memory_ok = saved.get("preferred_colors") == "purple,blue"
    store.close()

    print(json.dumps({
        "skill": {
            "cases": len(cases),
            "top1_accuracy": top1 / len(cases) if cases else 0.0,
            "top3_recall": top3 / len(cases) if cases else 0.0,
            "macro_f1": macro_f1(cases, router),
        },
        "workflow": {
            "cases": len(cases),
            "completion_rate": completed / len(cases) if cases else 0.0,
        },
        "memory": {
            "composite_color_normalization": memory_ok,
            "saved_preferences": saved,
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
