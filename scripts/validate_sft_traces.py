from __future__ import annotations

import hashlib
import json
import sys
import argparse
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT = PROJECT_ROOT / "data/sft/raw/creative_tool_traces_v0.jsonl"
REPORT = PROJECT_ROOT / "results/v2.0/sft_validation_v0.json"

ALLOWED_TOOLS = {
    "analyze_image",
    "optimize_prompt",
    "generate_image",
    "image_to_video",
}
ALLOWED_ROLES = {"system", "user", "assistant", "tool"}


def fail(errors: list[str], message: str) -> None:
    errors.append(message)


def validate_record(record: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not record.get("id"):
        fail(errors, "missing id")
    if not record.get("task_type"):
        fail(errors, "missing task_type")
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return ["messages must be a non-empty list"]

    previous_call_ids: set[str] = set()
    tool_count = 0
    success_count = 0
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            fail(errors, f"message[{index}] is not an object")
            continue
        role = message.get("role")
        if role not in ALLOWED_ROLES:
            fail(errors, f"message[{index}] has invalid role={role!r}")
        if role == "assistant" and message.get("tool_calls"):
            calls = message["tool_calls"]
            if not isinstance(calls, list) or len(calls) != 1:
                fail(errors, f"message[{index}] must contain exactly one tool call")
                continue
            call = calls[0]
            call_id = str(call.get("id", ""))
            function = call.get("function", {})
            name = function.get("name")
            if not call_id or call_id in previous_call_ids:
                fail(errors, f"invalid or duplicate call id at message[{index}]")
            previous_call_ids.add(call_id)
            if name not in ALLOWED_TOOLS:
                fail(errors, f"unknown tool={name!r}")
            try:
                arguments = json.loads(function.get("arguments", ""))
                if not isinstance(arguments, dict):
                    fail(errors, f"non-object arguments at message[{index}]")
            except (TypeError, json.JSONDecodeError):
                fail(errors, f"invalid JSON arguments at message[{index}]")
        elif role == "tool":
            tool_count += 1
            call_id = str(message.get("tool_call_id", ""))
            if call_id not in previous_call_ids:
                fail(errors, f"tool message[{index}] references unknown call id")
            if message.get("name") not in ALLOWED_TOOLS:
                fail(errors, f"tool message[{index}] has unknown name")
            try:
                payload = json.loads(message.get("content", ""))
                if not isinstance(payload, dict):
                    fail(errors, f"tool message[{index}] content is not an object")
                elif payload.get("ok") is True:
                    success_count += 1
            except (TypeError, json.JSONDecodeError):
                fail(errors, f"invalid JSON tool output at message[{index}]")

    if messages[-1].get("role") != "assistant":
        fail(errors, "last message must be assistant")
    task_type = record.get("task_type")
    if task_type in {"clarification", "termination"} and tool_count:
        fail(errors, f"{task_type} should not call tools")
    if task_type not in {"clarification", "termination"} and success_count == 0:
        fail(errors, "tool task has no successful tool output")
    return errors


def signature(record: dict[str, Any]) -> str:
    # Exclude the record id so repeated trajectories are counted as duplicates.
    payload = {key: value for key, value in record.items() if key != "id"}
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data/sft/raw/creative_tool_traces_v0.jsonl",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "results/v2.0/sft_validation_v0.json",
    )
    args = parser.parse_args()
    records = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    errors_by_id: dict[str, list[str]] = {}
    signatures = Counter()
    task_counts = Counter()

    for record in records:
        record_id = str(record.get("id", ""))
        errors = validate_record(record)
        if errors:
            errors_by_id[record_id] = errors
        signatures[signature(record)] += 1
        task_counts[str(record.get("task_type", "unknown"))] += 1

    duplicate_records = sum(count - 1 for count in signatures.values() if count > 1)
    report = {
        "total": len(records),
        "valid": len(records) - len(errors_by_id),
        "invalid": len(errors_by_id),
        "unique_trajectories": len(signatures),
        "duplicate_records": duplicate_records,
        "duplicate_rate": duplicate_records / len(records) if records else 0.0,
        "task_counts": dict(task_counts),
        "errors": errors_by_id,
        "note": "A high duplicate rate must be fixed before SFT; this is not a quality dataset yet.",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
