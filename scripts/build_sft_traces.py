from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import cycle
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.tools.contracts import ToolExecutionError  # noqa: E402
from creative_agent.tools.mock_tools import (  # noqa: E402
    AnalyzeImageTool,
    GenerateImageTool,
    ImageToVideoTool,
    OptimizePromptTool,
)


OUTPUT = PROJECT_ROOT / "data/sft/raw/creative_tool_traces_v0.jsonl"
REPORT = PROJECT_ROOT / "results/v2.0/sft_trace_build.json"

SYSTEM_MESSAGE = (
    "你是一个可靠的多模态创作 Agent。只能调用已提供的工具；"
    "遇到可恢复错误时有限重试，缺少必要信息时先澄清，"
    "遇到不可恢复错误时终止，不得重复提交有副作用的任务。"
)


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def assistant_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": compact(arguments),
                },
            }
        ],
    }


def tool_message(call_id: str, name: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": name,
        "content": compact(payload),
    }


def ok_payload(result) -> dict[str, Any]:
    return {
        "ok": True,
        "tool_name": result.tool_name,
        "data": result.data,
    }


def error_payload(exc: ToolExecutionError, tool_name: str) -> dict[str, Any]:
    return {
        "ok": False,
        "tool_name": tool_name,
        "error_type": exc.error_type,
        "message": exc.message,
        "retryable": exc.retryable,
    }


def base_messages(request: str) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": request},
    ]


def add_analysis(messages: list[dict[str, Any]], reference: str, call_no: int = 1) -> dict[str, Any]:
    call_id = f"call_{call_no}"
    args = {"image_ref": reference}
    messages.append(assistant_call(call_id, "analyze_image", args))
    result = AnalyzeImageTool().run(**args)
    messages.append(tool_message(call_id, "analyze_image", ok_payload(result)))
    return result.data


def add_prompt_optimization(
    messages: list[dict[str, Any]],
    request: str,
    analysis: dict[str, Any],
    call_no: int,
) -> dict[str, Any]:
    call_id = f"call_{call_no}"
    args = {
        "prompt": request,
        "style": str(analysis.get("style", "")),
        "aspect_ratio": "16:9",
    }
    messages.append(assistant_call(call_id, "optimize_prompt", args))
    result = OptimizePromptTool().run(**args)
    messages.append(tool_message(call_id, "optimize_prompt", ok_payload(result)))
    return result.data


def add_generation(
    messages: list[dict[str, Any]],
    prompt: str,
    call_no: int,
    fail_first: bool = False,
) -> dict[str, Any]:
    backend = GenerateImageTool(fail_first_call=fail_first)
    args = {"prompt": prompt, "aspect_ratio": "16:9"}
    call_id = f"call_{call_no}"
    messages.append(assistant_call(call_id, "generate_image", args))
    try:
        result = backend.run(**args)
        messages.append(tool_message(call_id, "generate_image", ok_payload(result)))
        return result.data
    except ToolExecutionError as exc:
        messages.append(tool_message(call_id, "generate_image", error_payload(exc, "generate_image")))
        retry_id = f"call_{call_no + 1}"
        messages.append(assistant_call(retry_id, "generate_image", args))
        result = backend.run(**args)
        messages.append(tool_message(retry_id, "generate_image", ok_payload(result)))
        return result.data


def add_video(
    messages: list[dict[str, Any]],
    image_ref: str,
    call_no: int,
    fail_first: bool = False,
    invalid_first: bool = False,
) -> dict[str, Any]:
    backend = ImageToVideoTool(fail_first_call=fail_first)
    args = {
        "image_ref": image_ref,
        "duration_seconds": 12 if invalid_first else 5,
        "motion": "slow camera push-in",
        "output_format": "mp4",
    }
    call_id = f"call_{call_no}"
    messages.append(assistant_call(call_id, "image_to_video", args))
    try:
        result = backend.run(**args)
        messages.append(tool_message(call_id, "image_to_video", ok_payload(result)))
        return result.data
    except ToolExecutionError as exc:
        messages.append(tool_message(call_id, "image_to_video", error_payload(exc, "image_to_video")))
        repaired = dict(args)
        repaired["duration_seconds"] = 5
        retry_id = f"call_{call_no + 1}"
        messages.append(assistant_call(retry_id, "image_to_video", repaired))
        result = backend.run(**repaired)
        messages.append(tool_message(retry_id, "image_to_video", ok_payload(result)))
        return result.data


def make_record(index: int, task_type: str, request: str, reference: str = "reference.png") -> dict[str, Any]:
    messages = base_messages(request)
    final_state = "SUCCEEDED"

    if task_type == "poster":
        analysis = add_analysis(messages, reference, 1)
        optimized = add_prompt_optimization(messages, request, analysis, 2)
        artifact = add_generation(messages, optimized["optimized_prompt"], 3)
        final = f"已完成海报生成，产物 ID 为 {artifact['artifact_id']}。"
    elif task_type == "video":
        analysis = add_analysis(messages, reference, 1)
        optimized = add_prompt_optimization(messages, request, analysis, 2)
        artifact = add_generation(messages, optimized["optimized_prompt"], 3)
        video = add_video(messages, artifact["artifact_id"], 4)
        final = f"已完成图片和视频生成，视频产物 ID 为 {video['artifact_id']}。"
    elif task_type == "image_timeout":
        analysis = add_analysis(messages, reference, 1)
        optimized = add_prompt_optimization(messages, request, analysis, 2)
        artifact = add_generation(messages, optimized["optimized_prompt"], 3, fail_first=True)
        final = f"图片服务首次超时，重试后已完成，产物 ID 为 {artifact['artifact_id']}。"
    elif task_type == "video_timeout":
        analysis = add_analysis(messages, reference, 1)
        optimized = add_prompt_optimization(messages, request, analysis, 2)
        artifact = add_generation(messages, optimized["optimized_prompt"], 3)
        video = add_video(messages, artifact["artifact_id"], 4, fail_first=True)
        final = f"视频服务首次超时，查询并重试后已完成，产物 ID 为 {video['artifact_id']}。"
    elif task_type == "video_repair":
        analysis = add_analysis(messages, reference, 1)
        optimized = add_prompt_optimization(messages, request, analysis, 2)
        artifact = add_generation(messages, optimized["optimized_prompt"], 3)
        video = add_video(messages, artifact["artifact_id"], 4, invalid_first=True)
        final = f"已修复视频时长参数并完成生成，产物 ID 为 {video['artifact_id']}。"
    elif task_type == "clarification":
        final_state = "CLARIFICATION_REQUIRED"
        final = "请先上传参考图片，并说明需要生成图片还是视频。"
    elif task_type == "termination":
        final_state = "FAILED_TERMINAL"
        final = "当前任务缺少可用的生成服务凭证，无法继续提交任务；已安全终止。"
    else:
        raise ValueError(f"Unknown task type: {task_type}")

    messages.append({"role": "assistant", "content": final})
    return {
        "id": f"trace_{index:04d}",
        "task_type": task_type,
        "messages": messages,
        "final_state": final_state,
        "source": "deterministic_mock_executor",
        "validation": {
            "tools_executed": task_type not in {"clarification", "termination"},
            "side_effect_backend": "mock",
            "review_required": True,
        },
    }


def main() -> None:
    requests = {
        "poster": [
            "根据参考图制作一张紫蓝色赛博朋克海报",
            "把参考图改成适合咖啡店宣传的竖版海报",
            "根据参考图设计一张简洁的品牌宣传图",
            "保留主体和文字，制作一张现代商业海报",
        ],
        "video": [
            "根据参考图制作海报，然后生成5秒宣传视频",
            "完成图片创作后生成一个慢速推镜头短视频",
            "把参考图做成宣传海报并继续生成视频",
        ],
        "image_timeout": ["生成图片，服务失败时自动重试"],
        "video_timeout": ["生成图片后生成视频，视频服务超时需要恢复"],
        "video_repair": ["生成视频，发现时长参数错误时自动修复"],
        "clarification": ["帮我把它做成视频"],
        "termination": ["调用生成服务完成这项任务"],
    }
    counts = {
        "poster": 60,
        "video": 50,
        "image_timeout": 30,
        "video_timeout": 20,
        "video_repair": 20,
        "clarification": 10,
        "termination": 10,
    }

    records = []
    index = 0
    for task_type, count in counts.items():
        request_cycle = cycle(requests[task_type])
        for _ in range(count):
            request = next(request_cycle)
            records.append(make_record(index, task_type, request))
            index += 1

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    report = {
        "total": len(records),
        "task_counts": dict(Counter(record["task_type"] for record in records)),
        "output": str(OUTPUT),
        "note": "Generated by deterministic Mock tools; human review is required before SFT.",
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
