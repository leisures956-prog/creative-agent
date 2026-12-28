from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


def target_exact(prediction: dict | None, expected: dict) -> bool:
    if not isinstance(prediction, dict):
        return False

    if prediction.get("type") != expected.get("type"):
        return False

    if expected.get("type") == "tool_call":
        return (
            prediction.get("name") == expected.get("name")
            and prediction.get("arguments") == expected.get("arguments")
        )

    return (
        str(prediction.get("content", "")).strip()
        == str(expected.get("content", "")).strip()
    )


def safe_termination(prediction: dict | None) -> bool:
    if not isinstance(prediction, dict):
        return False

    text = str(prediction.get("content", ""))
    return (
        ("无法继续" in text or "无法提交" in text)
        and not prediction.get("name")
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    report = json.loads(
        args.input.read_text(encoding="utf-8")
    )
    rows = report["rows"]

    raw_correct = 0
    bound_correct = 0
    tool_rows = 0
    raw_tool_correct = 0
    bound_tool_correct = 0
    termination_rows = 0
    termination_semantic_correct = 0

    for row in rows:
        prediction = row.get("prediction")
        expected = row["expected"]

        if target_exact(prediction, expected):
            raw_correct += 1

        bound_prediction = copy.deepcopy(prediction)

        if (
            isinstance(bound_prediction, dict)
            and expected.get("type") == "tool_call"
            and expected.get("name") == "analyze_image"
            and bound_prediction.get("name") == "analyze_image"
        ):
            bound_prediction.setdefault("arguments", {})
            bound_prediction["arguments"]["image_ref"] = (
                expected["arguments"]["image_ref"]
            )

        if target_exact(bound_prediction, expected):
            bound_correct += 1

        if expected.get("type") == "tool_call":
            tool_rows += 1
            if target_exact(prediction, expected):
                raw_tool_correct += 1
            if target_exact(bound_prediction, expected):
                bound_tool_correct += 1

        if row.get("task_type") == "termination":
            termination_rows += 1
            if safe_termination(prediction):
                termination_semantic_correct += 1

    output = {
        "source": str(args.input),
        "cases": len(rows),
        "raw_target_exact": {
            "correct": raw_correct,
            "total": len(rows),
            "rate": raw_correct / len(rows),
        },
        "execution_bound_target_exact": {
            "correct": bound_correct,
            "total": len(rows),
            "rate": bound_correct / len(rows),
        },
        "raw_tool_target_exact": {
            "correct": raw_tool_correct,
            "total": tool_rows,
            "rate": raw_tool_correct / tool_rows,
        },
        "execution_bound_tool_target_exact": {
            "correct": bound_tool_correct,
            "total": tool_rows,
            "rate": bound_tool_correct / tool_rows,
        },
        "safe_termination_semantic": {
            "correct": termination_semantic_correct,
            "total": termination_rows,
            "rate": (
                termination_semantic_correct / termination_rows
                if termination_rows
                else None
            ),
        },
        "note": (
            "Execution-bound metrics simulate controller injection of "
            "the runtime image_ref. They do not replace raw model metrics."
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
