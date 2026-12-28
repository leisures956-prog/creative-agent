from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPECTED = {
    "poster": ["analyze_image", "optimize_prompt", "generate_image"],
    "video": ["analyze_image", "optimize_prompt", "generate_image", "image_to_video"],
    "image_timeout": ["analyze_image", "optimize_prompt", "generate_image", "generate_image"],
    "video_timeout": [
        "analyze_image",
        "optimize_prompt",
        "generate_image",
        "image_to_video",
        "image_to_video",
    ],
    "video_repair": [
        "analyze_image",
        "optimize_prompt",
        "generate_image",
        "image_to_video",
        "image_to_video",
    ],
    "clarification": [],
    "termination": [],
}


def audit_record(record: dict) -> list[str]:
    errors = []
    task_type = record.get("task_type")
    calls = []
    tool_payloads = []

    for message in record.get("messages", []):
        if message.get("role") == "assistant" and message.get("tool_calls"):
            call = message["tool_calls"][0]
            function = call.get("function", {})
            try:
                arguments = json.loads(function.get("arguments", "{}"))
            except (TypeError, json.JSONDecodeError):
                arguments = {}
            calls.append((function.get("name"), arguments))
        elif message.get("role") == "tool":
            try:
                tool_payloads.append(json.loads(message.get("content", "{}")))
            except (TypeError, json.JSONDecodeError):
                tool_payloads.append({})

    actual = [name for name, _ in calls]
    expected = EXPECTED.get(task_type)
    if expected is None:
        errors.append(f"unknown task_type={task_type!r}")
    elif actual != expected:
        errors.append(f"tool order mismatch: actual={actual}, expected={expected}")

    if task_type in {"clarification", "termination"}:
        if record.get("final_state") not in {"CLARIFICATION_REQUIRED", "FAILED_TERMINAL"}:
            errors.append("invalid final_state for non-tool task")

    if task_type == "image_timeout":
        if not any(payload.get("error_type") == "provider_timeout" for payload in tool_payloads):
            errors.append("missing provider_timeout")

    if task_type == "video_timeout":
        if not any(payload.get("error_type") == "provider_timeout" for payload in tool_payloads):
            errors.append("missing provider_timeout")

    if task_type == "video_repair":
        video_calls = [args for name, args in calls if name == "image_to_video"]
        if len(video_calls) != 2:
            errors.append("expected two image_to_video calls")
        elif not (video_calls[0].get("duration_seconds", 0) > 10 and video_calls[1].get("duration_seconds") == 5):
            errors.append(f"invalid duration repair: {video_calls}")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data/sft/raw/creative_tool_traces_v1.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results/v2.0/sft_audit_v1.json",
    )
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    errors_by_id = {}
    task_counts = Counter()
    for record in records:
        task_type = str(record.get("task_type", "unknown"))
        task_counts[task_type] += 1
        errors = audit_record(record)
        if errors:
            errors_by_id[str(record.get("id", ""))] = errors

    report = {
        "total": len(records),
        "passed": len(records) - len(errors_by_id),
        "failed": len(errors_by_id),
        "task_counts": dict(task_counts),
        "errors": errors_by_id,
        "note": "Semantic audit checks expected tool order and recovery behavior; it does not replace human review.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
