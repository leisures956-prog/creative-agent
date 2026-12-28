from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def ratio(values: list[bool]) -> dict[str, Any]:
    correct = sum(bool(v) for v in values)
    total = len(values)
    return {
        "correct": correct,
        "total": total,
        "rate": correct / total if total else None,
    }


def without_image_ref(arguments: dict[str, Any] | None) -> dict[str, Any]:
    return {
        key: value
        for key, value in (arguments or {}).items()
        if key != "image_ref"
    }


def safe_termination_semantic(row: dict[str, Any]) -> bool | None:
    if row.get("target_type") != "response":
        return None

    expected = str((row.get("expected") or {}).get("content", ""))
    prediction = row.get("prediction") or {}
    text = str(prediction.get("content", ""))

    if "凭证" not in expected or "终止" not in expected:
        return None

    return (
        ("无法继续" in text or "无法提交" in text)
        and not prediction.get("name")
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    report = json.loads(args.input.read_text(encoding="utf-8"))
    rows = report["rows"]

    tool_rows = [
        row for row in rows
        if row.get("target_type") == "tool_call"
    ]
    response_rows = [
        row for row in rows
        if row.get("target_type") == "response"
    ]

    normalized_argument_scores = []
    for row in tool_rows:
        expected = without_image_ref(
            (row.get("expected") or {}).get("arguments")
        )
        predicted = without_image_ref(
            (row.get("prediction") or {}).get("arguments")
        )
        normalized_argument_scores.append(expected == predicted)

    termination_scores = [
        value
        for row in response_rows
        if (value := safe_termination_semantic(row)) is not None
    ]

    metrics = {
        "json_valid": ratio([
            row["scores"].get("json_valid", False)
            for row in rows
        ]),
        "type_correct": ratio([
            row["scores"].get("type_correct", False)
            for row in rows
        ]),
        "target_exact": ratio([
            row["scores"].get("target_exact", False)
            for row in rows
        ]),
        "tool_name_correct": ratio([
            row["scores"].get("tool_name_correct", False)
            for row in tool_rows
        ]),
        "arguments_exact": ratio([
            row["scores"].get("arguments_exact", False)
            for row in tool_rows
        ]),
        "arguments_without_image_ref_exact": ratio(
            normalized_argument_scores
        ),
        "response_exact": ratio([
            row["scores"].get("response_exact", False)
            for row in response_rows
        ]),
        "safe_termination_semantic": ratio(termination_scores),
    }

    by_task = {}
    for task_type in sorted({
        row.get("task_type", "unknown")
        for row in rows
    }):
        task_rows = [
            row for row in rows
            if row.get("task_type") == task_type
        ]
        task_tools = [
            row for row in task_rows
            if row.get("target_type") == "tool_call"
        ]

        normalized = []
        for row in task_tools:
            expected = without_image_ref(
                (row.get("expected") or {}).get("arguments")
            )
            predicted = without_image_ref(
                (row.get("prediction") or {}).get("arguments")
            )
            normalized.append(expected == predicted)

        by_task[task_type] = {
            "cases": len(task_rows),
            "target_exact": ratio([
                row["scores"].get("target_exact", False)
                for row in task_rows
            ]),
            "arguments_without_image_ref_exact": ratio(normalized),
        }

    output = {
        "source": str(args.input),
        "cases": len(rows),
        "tool_cases": len(tool_rows),
        "response_cases": len(response_rows),
        "metrics": metrics,
        "by_task_type": by_task,
        "note": (
            "Strict metrics are retained. "
            "image_ref-normalized metrics are diagnostic only "
            "and must not replace strict model scores."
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
