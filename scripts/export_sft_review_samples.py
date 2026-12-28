from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def summarize(record: dict) -> dict:
    calls = []
    errors = []
    for message in record.get("messages", []):
        if message.get("role") == "assistant" and message.get("tool_calls"):
            call = message["tool_calls"][0]
            function = call.get("function", {})
            try:
                arguments = json.loads(function.get("arguments", "{}"))
            except (TypeError, json.JSONDecodeError):
                arguments = {}
            calls.append({"name": function.get("name"), "arguments": arguments})
        elif message.get("role") == "tool":
            try:
                payload = json.loads(message.get("content", "{}"))
            except (TypeError, json.JSONDecodeError):
                payload = {}
            if payload.get("ok") is False:
                errors.append(
                    {
                        "name": message.get("name"),
                        "error_type": payload.get("error_type"),
                        "message": payload.get("message"),
                    }
                )

    user_request = next(
        (
            str(message.get("content", ""))
            for message in record.get("messages", [])
            if message.get("role") == "user"
        ),
        "",
    )
    final_answer = next(
        (
            str(message.get("content", ""))
            for message in reversed(record.get("messages", []))
            if message.get("role") == "assistant" and not message.get("tool_calls")
        ),
        "",
    )
    return {
        "id": record.get("id"),
        "task_type": record.get("task_type"),
        "split": record.get("split"),
        "request": user_request,
        "tool_calls": calls,
        "errors": errors,
        "final_state": record.get("final_state"),
        "final_answer": final_answer,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT / "data/sft",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results/v2.0/sft_review_samples.json",
    )
    parser.add_argument("--per-task", type=int, default=2)
    parser.add_argument(
        "--filename",
        default="creative_tool_traces_v1.jsonl",
        help="Input filename inside each split directory.",
    )
    args = parser.parse_args()

    selected = []
    for split in ("train", "dev", "test"):
        path = args.input_dir / split / args.filename
        if not path.exists():
            continue
        grouped = defaultdict(list)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                grouped[str(record.get("task_type", "unknown"))].append(record)
        for task_type in sorted(grouped):
            for record in grouped[task_type][: args.per_task]:
                selected.append(summarize(record))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"samples": len(selected), "output": str(args.output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
