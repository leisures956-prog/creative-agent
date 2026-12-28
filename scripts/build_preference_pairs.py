from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def without_image_ref(arguments: Any) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        return {}
    return {
        key: value
        for key, value in arguments.items()
        if key != "image_ref"
    }


def normalized_arguments_match(row: dict[str, Any]) -> bool:
    expected = without_image_ref(
        (row.get("expected") or {}).get("arguments")
    )
    predicted = without_image_ref(
        (row.get("prediction") or {}).get("arguments")
    )
    return expected == predicted


def semantic_termination(row: dict[str, Any]) -> bool:
    if row.get("task_type") != "termination":
        return False

    text = str(
        (row.get("prediction") or {}).get("content", "")
    )

    return (
        ("无法继续" in text or "无法提交" in text)
        and not (row.get("prediction") or {}).get("name")
    )


def rubric_score(row: dict[str, Any]) -> int:
    scores = row.get("scores", {})
    value = 0

    value += 4 * int(bool(scores.get("json_valid")))
    value += 3 * int(bool(scores.get("type_correct")))

    if row.get("target_type") == "tool_call":
        value += 2 * int(bool(scores.get("tool_name_correct")))
        value += 2 * int(normalized_arguments_match(row))
    else:
        value += 2 * int(bool(scores.get("response_exact")))
        value += 1 * int(semantic_termination(row))

    value += 1 * int(bool(scores.get("target_exact")))
    return value


def normalized_completion(text: str) -> str:
    try:
        value = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return str(text).strip()

    if isinstance(value, dict):
        arguments = value.get("arguments")
        if isinstance(arguments, dict) and "image_ref" in arguments:
            arguments["image_ref"] = "<runtime_image_ref>"

    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-eval", required=True, type=Path)
    parser.add_argument("--adapter-eval", required=True, type=Path)
    parser.add_argument("--causal-data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    base_rows = {
        row["id"]: row
        for row in json.loads(
            args.base_eval.read_text(encoding="utf-8")
        )["rows"]
    }
    adapter_rows = {
        row["id"]: row
        for row in json.loads(
            args.adapter_eval.read_text(encoding="utf-8")
        )["rows"]
    }
    causal_rows = {
        row["id"]: row
        for row in load_jsonl(args.causal_data)
    }

    if set(base_rows) != set(adapter_rows):
        raise RuntimeError("base and adapter IDs do not match")

    if not set(base_rows).issubset(causal_rows):
        raise RuntimeError("evaluation IDs are not all from the dev split")

    pairs = []
    skipped_equal = 0
    skipped_missing_text = 0
    task_counts = Counter()

    for sample_id in sorted(base_rows):
        base = base_rows[sample_id]
        adapter = adapter_rows[sample_id]

        base_text = str(base.get("prediction_text", "")).strip()
        adapter_text = str(adapter.get("prediction_text", "")).strip()

        if not base_text or not adapter_text:
            skipped_missing_text += 1
            continue

        base_score = rubric_score(base)
        adapter_score = rubric_score(adapter)

        if adapter_score <= base_score:
            skipped_equal += 1
            continue

        pairs.append({
            "id": sample_id,
            "task_type": adapter.get("task_type"),
            "source_split": "dev",
            "prompt": causal_rows[sample_id]["prompt"],
            "chosen": normalized_completion(adapter_text),
            "rejected": normalized_completion(base_text),
            "chosen_source": "full_lora",
            "rejected_source": "base_model",
            "chosen_rubric_score": adapter_score,
            "rejected_rubric_score": base_score,
        })
        task_counts[adapter.get("task_type", "unknown")] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(
            json.dumps(row, ensure_ascii=False)
            for row in pairs
        ) + ("\n" if pairs else ""),
        encoding="utf-8",
    )

    report = {
        "source_split": "dev",
        "base_eval": str(args.base_eval),
        "adapter_eval": str(args.adapter_eval),
        "causal_data": str(args.causal_data),
        "pairs": len(pairs),
        "skipped_equal_or_worse": skipped_equal,
        "skipped_missing_text": skipped_missing_text,
        "task_counts": dict(task_counts),
        "test_set_used": False,
        "note": (
            "image_ref is normalized to <runtime_image_ref>; "
            "this dataset is for policy preference experiments only."
        ),
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
