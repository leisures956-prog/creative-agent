from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.skills import SkillRouter


def main() -> None:
    cases_path = PROJECT_ROOT / "data" / "benchmark" / "skill_cases.jsonl"
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    router = SkillRouter()
    top1 = 0
    top3 = 0
    labels = sorted({case["expected"] for case in cases})
    per_label_top1: dict[str, dict[str, int]] = {
        label: {"tp": 0, "fp": 0, "fn": 0} for label in labels
    }
    per_label_top3: dict[str, dict[str, int]] = {
        label: {"tp": 0, "fp": 0, "fn": 0} for label in labels
    }

    for case in cases:
        predicted = [match.skill.name for match in router.route(case["query"], top_k=3)]
        expected = case["expected"]
        if predicted and predicted[0] == expected:
            top1 += 1
        if expected in predicted:
            top3 += 1
        top1_prediction = predicted[:1]
        for label in labels:
            if label == expected and label in top1_prediction:
                per_label_top1[label]["tp"] += 1
            elif label != expected and label in top1_prediction:
                per_label_top1[label]["fp"] += 1
            elif label == expected and label not in top1_prediction:
                per_label_top1[label]["fn"] += 1

            if label == expected and label in predicted:
                per_label_top3[label]["tp"] += 1
            elif label != expected and label in predicted:
                per_label_top3[label]["fp"] += 1
            elif label == expected and label not in predicted:
                per_label_top3[label]["fn"] += 1

    def macro_f1(per_label: dict[str, dict[str, int]]) -> float:
        f1_values = []
        for values in per_label.values():
            precision_den = values["tp"] + values["fp"]
            recall_den = values["tp"] + values["fn"]
            precision = values["tp"] / precision_den if precision_den else 0.0
            recall = values["tp"] / recall_den if recall_den else 0.0
            f1_values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        return sum(f1_values) / len(f1_values) if f1_values else 0.0

    result = {
        "cases": len(cases),
        "top1_accuracy": top1 / len(cases) if cases else 0.0,
        "top3_recall": top3 / len(cases) if cases else 0.0,
        "macro_f1": macro_f1(per_label_top1),
        "macro_f1_top3_candidates": macro_f1(per_label_top3),
        "per_label": per_label_top1,
        "per_label_top3_candidates": per_label_top3,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
