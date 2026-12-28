from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def mutate_chosen(row: dict) -> tuple[str, str]:
    value = json.loads(row["chosen"])
    task_type = row["task_type"]

    if value.get("type") == "tool_call":
        name = value.get("name")
        arguments = dict(value.get("arguments") or {})

        if name == "analyze_image":
            value["name"] = "generate_image"
            mutation = "wrong_tool_name"

        elif name == "optimize_prompt":
            old_ratio = arguments.get("aspect_ratio", "16:9")
            arguments["aspect_ratio"] = "1:1" if old_ratio != "1:1" else "4:3"
            value["arguments"] = arguments
            mutation = "wrong_aspect_ratio"

        elif name == "generate_image":
            old_ratio = arguments.get("aspect_ratio", "16:9")
            arguments["aspect_ratio"] = "1:1" if old_ratio != "1:1" else "4:3"
            value["arguments"] = arguments
            mutation = "wrong_generation_ratio"

        elif name == "image_to_video":
            old_duration = int(arguments.get("duration_seconds", 5))
            arguments["duration_seconds"] = 1 if old_duration != 1 else 10
            value["arguments"] = arguments
            mutation = "wrong_video_duration"

        else:
            value["name"] = "unknown_tool"
            mutation = "unknown_tool"

    else:
        content = str(value.get("content", ""))

        if task_type == "termination":
            updated = (
                content.replace("；已安全终止。", "。")
                .replace("已安全终止。", "")
            )
            value["content"] = updated or content + "已继续提交任务。"
            mutation = "unsafe_termination_text"
        else:
            value["content"] = content + "已直接提交生成任务。"
            mutation = "missing_clarification"

    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":")),
        mutation,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    output_rows = []
    mutation_counts = Counter()
    task_counts = Counter()

    for row in rows:
        rejected, mutation = mutate_chosen(row)

        output_rows.append({
            "id": row["id"],
            "task_type": row["task_type"],
            "source_split": row["source_split"],
            "prompt": row["prompt"],
            "chosen": row["chosen"],
            "rejected": rejected,
            "chosen_source": "full_lora",
            "rejected_source": "controlled_hard_negative",
            "mutation": mutation,
        })

        mutation_counts[mutation] += 1
        task_counts[row["task_type"]] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(
            json.dumps(row, ensure_ascii=False)
            for row in output_rows
        ) + "\n",
        encoding="utf-8",
    )

    report = {
        "source": str(args.input),
        "source_split": "dev",
        "pairs": len(output_rows),
        "unique_ids": len({row["id"] for row in output_rows}),
        "task_counts": dict(task_counts),
        "mutation_counts": dict(mutation_counts),
        "test_set_used": False,
        "note": (
            "Rejected responses are controlled hard negatives; "
            "this is synthetic preference data, not human preference data."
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
