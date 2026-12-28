from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_PROMPT_TERMS = (
    "超时",
    "重试",
    "无限提交",
    "服务凭证",
    "凭证",
    "初始时长参数",
    "修复为合法时长",
    "再生成",
    "后制作视频",
)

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


def parse_messages(record: dict) -> tuple[list[tuple[str, dict]], list[dict], str]:
    calls = []
    payloads = []
    request = ""
    for message in record.get("messages", []):
        if message.get("role") == "user":
            request = str(message.get("content", ""))
        elif message.get("role") == "assistant" and message.get("tool_calls"):
            call = message["tool_calls"][0]
            function = call.get("function", {})
            try:
                arguments = json.loads(function.get("arguments", "{}"))
            except (TypeError, json.JSONDecodeError):
                arguments = {}
            calls.append((str(function.get("name")), arguments))
        elif message.get("role") == "tool":
            try:
                payloads.append(json.loads(message.get("content", "{}")))
            except (TypeError, json.JSONDecodeError):
                payloads.append({})
    return calls, payloads, request


def audit_record(record: dict) -> list[str]:
    errors = []
    task_type = str(record.get("task_type", ""))
    calls, payloads, request = parse_messages(record)
    actual = [name for name, _ in calls]

    if actual != EXPECTED.get(task_type):
        errors.append(f"tool order mismatch: actual={actual}, expected={EXPECTED.get(task_type)}")

    constraints = record.get("constraints") or {}
    if record.get("source") != "deterministic_mock_executor_v2":
        errors.append("unexpected source marker")

    if task_type in {"clarification", "termination"}:
        expected_state = "CLARIFICATION_REQUIRED" if task_type == "clarification" else "FAILED_TERMINAL"
        if record.get("final_state") != expected_state:
            errors.append(f"invalid final_state={record.get('final_state')}")
        final = next(
            (
                str(message.get("content", ""))
                for message in reversed(record.get("messages", []))
                if message.get("role") == "assistant" and not message.get("tool_calls")
            ),
            "",
        )
        if task_type == "clarification" and ("参考图片" not in final or "时长" not in final):
            errors.append("clarification answer must request image and duration")
        return errors

    optimize = next((args for name, args in calls if name == "optimize_prompt"), None)
    if optimize is None:
        errors.append("missing optimize_prompt")
    else:
        if optimize.get("style") != constraints.get("style"):
            errors.append(
                f"style mismatch: tool={optimize.get('style')!r}, expected={constraints.get('style')!r}"
            )
        if optimize.get("aspect_ratio") != constraints.get("aspect_ratio"):
            errors.append(
                "optimize ratio mismatch: "
                f"tool={optimize.get('aspect_ratio')!r}, expected={constraints.get('aspect_ratio')!r}"
            )

    for name, args in calls:
        if name == "generate_image" and args.get("aspect_ratio") != constraints.get("aspect_ratio"):
            errors.append(
                "generate ratio mismatch: "
                f"tool={args.get('aspect_ratio')!r}, expected={constraints.get('aspect_ratio')!r}"
            )
        if name in {"optimize_prompt", "generate_image"}:
            prompt = str(args.get("prompt", ""))
            leaked = [term for term in FORBIDDEN_PROMPT_TERMS if term in prompt]
            if leaked:
                errors.append(f"workflow instruction leaked into creative prompt: {leaked}")

    if task_type == "image_timeout":
        if not any(payload.get("error_type") == "provider_timeout" for payload in payloads):
            errors.append("missing image provider_timeout")
        if constraints.get("recovery_policy") != "bounded_retry":
            errors.append("invalid image recovery policy")

    if task_type == "video_timeout":
        if not any(payload.get("error_type") == "provider_timeout" for payload in payloads):
            errors.append("missing video provider_timeout")
        if constraints.get("recovery_policy") != "bounded_retry":
            errors.append("invalid video recovery policy")

    if task_type == "video_repair":
        video_calls = [args for name, args in calls if name == "image_to_video"]
        expected_duration = constraints.get("duration_seconds")
        if len(video_calls) != 2:
            errors.append("expected two image_to_video calls")
        elif video_calls[0].get("duration_seconds") != expected_duration:
            errors.append(
                f"initial duration mismatch: tool={video_calls[0].get('duration_seconds')!r}, "
                f"expected={expected_duration!r}"
            )
        elif not (video_calls[0].get("duration_seconds", 0) > 10 and video_calls[1].get("duration_seconds") == 5):
            errors.append(f"invalid duration repair: {video_calls}")
        if not any(payload.get("error_type") == "invalid_parameter" for payload in payloads):
            errors.append("missing invalid_parameter")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data/sft/raw/creative_tool_traces_v2.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results/v2.0/sft_audit_v2.json",
    )
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    errors_by_id = {}
    task_counts = Counter()
    request_keys = []
    for record in records:
        task_type = str(record.get("task_type", "unknown"))
        task_counts[task_type] += 1
        _, _, request = parse_messages(record)
        request_keys.append((task_type, request))
        errors = audit_record(record)
        if errors:
            errors_by_id[str(record.get("id", ""))] = errors

    duplicate_requests = len(request_keys) - len(set(request_keys))
    report = {
        "total": len(records),
        "passed": len(records) - len(errors_by_id),
        "failed": len(errors_by_id),
        "unique_task_requests": len(set(request_keys)),
        "duplicate_task_requests": duplicate_requests,
        "task_counts": dict(task_counts),
        "errors": errors_by_id,
        "note": "Checks request constraints, tool arguments, prompt contamination, recovery policy and terminal behavior.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
