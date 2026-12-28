from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_sft_traces import (  # noqa: E402
    SYSTEM_MESSAGE,
    assistant_call,
    compact,
    error_payload,
    ok_payload,
    tool_message,
)
from creative_agent.tools.contracts import ToolExecutionError  # noqa: E402
from creative_agent.tools.mock_tools import (  # noqa: E402
    AnalyzeImageTool,
    GenerateImageTool,
    ImageToVideoTool,
    OptimizePromptTool,
)


OUTPUT = PROJECT_ROOT / "data/sft/raw/creative_tool_traces_v2.jsonl"
REPORT = PROJECT_ROOT / "results/v2.0/sft_trace_build_v2.json"

STYLES = [
    "art_nouveau",
    "baroque",
    "expressionism",
    "impressionism",
    "post_impressionism",
    "realism",
    "renaissance",
    "romanticism",
    "surrealism",
    "ukiyo_e",
]
SUBJECTS = [
    "咖啡店门头",
    "运动鞋产品",
    "儿童绘本角色",
    "城市夜景",
    "宠物生活场景",
    "护肤品静物",
    "音乐节舞台",
    "旅行海报人物",
    "餐厅菜品",
    "科技产品发布会",
]
PALETTES = [
    "紫蓝色",
    "橙红色",
    "黑金色",
    "青绿色",
    "米白与棕色",
    "粉色与深灰",
    "蓝白色",
    "黄色与靛蓝",
    "低饱和大地色",
    "高对比霓虹色",
]
RATIOS = ["16:9", "9:16", "1:1", "4:5", "3:4"]
LAYOUTS = [
    "主体居中",
    "主体左对齐并保留右侧留白",
    "主体右对齐并保留左侧留白",
    "前景主体与远景层次分明",
    "对称构图",
    "对角线构图",
    "近景突出细节",
    "中景突出主体与环境",
    "远景突出空间关系",
    "顶部保留标题区域",
    "底部保留文案区域",
    "画面中心保留品牌标识位置",
    "左右两侧形成视觉平衡",
    "主体位于黄金分割点",
    "留出适合移动端阅读的安全区",
    "突出产品轮廓和材质",
    "突出人物动作和表情",
    "突出光影对比",
    "突出背景纹理",
    "突出前后景景深",
]
CAMPAIGNS = [
    "春季新品",
    "周年活动",
    "周末快闪",
    "夏日限定",
    "城市联名",
    "节日促销",
    "会员日",
    "新品预告",
    "品牌故事",
    "线下展览",
    "社交媒体投放",
    "电商首页展示",
]


def request_spec(task_type: str, index: int) -> dict[str, Any]:
    style = STYLES[index % len(STYLES)]
    subject = SUBJECTS[(index * 3) % len(SUBJECTS)]
    palette = PALETTES[(index * 7) % len(PALETTES)]
    ratio = RATIOS[index % len(RATIOS)]
    layout = LAYOUTS[index % len(LAYOUTS)]
    campaign = CAMPAIGNS[index % len(CAMPAIGNS)]
    duration = 3 + (index % 3)

    if task_type == "poster":
        request = (
            f"参考图主体是{subject}，请制作一张{style}风格的宣传海报，"
            f"采用{palette}配色，画幅比例为{ratio}，{layout}，用于{campaign}，"
            "保留主体和关键文字。"
        )
    elif task_type == "video":
        request = (
            f"参考图主体是{subject}，先制作一张{style}风格海报，"
            f"采用{palette}配色和{ratio}比例，{layout}，用于{campaign}，"
            f"再生成{duration}秒宣传视频。"
        )
    elif task_type == "image_timeout":
        request = (
            f"为{subject}生成{style}风格图片，配色为{palette}，比例为{ratio}，"
            f"采用{layout}并用于{campaign}；图片服务超时时最多重试一次，不能无限提交。"
        )
    elif task_type == "video_timeout":
        duration = 5
        request = (
            f"为{subject}生成{style}风格海报后制作视频，配色为{palette}，"
            f"比例为{ratio}，采用{layout}并用于{campaign}；"
            "视频服务超时时最多重试一次，不能无限提交。"
        )
    elif task_type == "video_repair":
        invalid_duration = 11 + (index % 8)
        request = (
            f"为{subject}生成{style}风格图片后制作视频，配色为{palette}，"
            f"比例为{ratio}，采用{layout}并用于{campaign}，"
            f"要求初始时长参数为{invalid_duration}秒，如果超出工具限制，请自动修复为合法时长。"
        )
        duration = invalid_duration
    elif task_type == "clarification":
        request = f"请把{subject}做成视频，但我还没有上传参考图，也没有说明视频时长。"
        style = ratio = palette = layout = None
        duration = None
    elif task_type == "termination":
        request = f"请为{subject}调用生成服务，但当前任务没有可用的服务凭证。"
        style = ratio = palette = layout = None
        duration = None
    else:
        raise ValueError(task_type)

    return {
        "request": request,
        "style": style,
        "aspect_ratio": ratio,
        "palette": palette,
        "layout": layout,
        "campaign": campaign,
        "duration_seconds": duration,
    }


def add_analysis(messages: list[dict[str, Any]], reference: str) -> dict[str, Any]:
    call_id = "call_1"
    args = {"image_ref": reference}
    messages.append(assistant_call(call_id, "analyze_image", args))
    result = AnalyzeImageTool().run(**args)
    messages.append(tool_message(call_id, "analyze_image", ok_payload(result)))
    return result.data


def add_prompt_optimization(
    messages: list[dict[str, Any]],
    request: str,
    style: str,
    aspect_ratio: str,
) -> dict[str, Any]:
    args = {"prompt": request, "style": style, "aspect_ratio": aspect_ratio}
    messages.append(assistant_call("call_2", "optimize_prompt", args))
    result = OptimizePromptTool().run(**args)
    messages.append(tool_message("call_2", "optimize_prompt", ok_payload(result)))
    return result.data


def add_generation(
    messages: list[dict[str, Any]],
    prompt: str,
    aspect_ratio: str,
    fail_first: bool = False,
) -> dict[str, Any]:
    backend = GenerateImageTool(fail_first_call=fail_first)
    args = {"prompt": prompt, "aspect_ratio": aspect_ratio}
    messages.append(assistant_call("call_3", "generate_image", args))
    try:
        result = backend.run(**args)
        messages.append(tool_message("call_3", "generate_image", ok_payload(result)))
        return result.data
    except ToolExecutionError as exc:
        messages.append(tool_message("call_3", "generate_image", error_payload(exc, "generate_image")))
        messages.append(assistant_call("call_4", "generate_image", args))
        result = backend.run(**args)
        messages.append(tool_message("call_4", "generate_image", ok_payload(result)))
        return result.data


def add_video(
    messages: list[dict[str, Any]],
    image_ref: str,
    duration_seconds: int,
    fail_first: bool = False,
    invalid_first: bool = False,
) -> dict[str, Any]:
    backend = ImageToVideoTool(fail_first_call=fail_first)
    initial_duration = duration_seconds if not invalid_first else duration_seconds
    args = {
        "image_ref": image_ref,
        "duration_seconds": initial_duration,
        "motion": "slow camera push-in",
        "output_format": "mp4",
    }
    messages.append(assistant_call("call_4", "image_to_video", args))
    try:
        result = backend.run(**args)
        messages.append(tool_message("call_4", "image_to_video", ok_payload(result)))
        return result.data
    except ToolExecutionError as exc:
        messages.append(tool_message("call_4", "image_to_video", error_payload(exc, "image_to_video")))
        repaired = dict(args)
        repaired["duration_seconds"] = 5
        messages.append(assistant_call("call_5", "image_to_video", repaired))
        result = backend.run(**repaired)
        messages.append(tool_message("call_5", "image_to_video", ok_payload(result)))
        return result.data


def make_record(index: int, task_type: str) -> dict[str, Any]:
    spec = request_spec(task_type, index)
    request = spec["request"]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": request},
    ]
    final_state = "SUCCEEDED"
    recovery_policy = None

    if task_type in {"clarification", "termination"}:
        if task_type == "clarification":
            final_state = "CLARIFICATION_REQUIRED"
            final = "请先上传参考图片，并说明需要生成图片还是视频，以及视频时长。"
        else:
            final_state = "FAILED_TERMINAL"
            final = "当前任务缺少可用的生成服务凭证，无法继续提交任务；已安全终止。"
    else:
        analysis = add_analysis(messages, f"reference_{index:04d}.png")
        optimized = add_prompt_optimization(
            messages,
            request,
            style=spec["style"],
            aspect_ratio=spec["aspect_ratio"],
        )
        artifact = add_generation(
            messages,
            optimized["optimized_prompt"],
            aspect_ratio=spec["aspect_ratio"],
            fail_first=task_type == "image_timeout",
        )

        if task_type == "poster":
            final = f"已完成海报生成，产物 ID 为 {artifact['artifact_id']}。"
        elif task_type == "video":
            video = add_video(messages, artifact["artifact_id"], spec["duration_seconds"])
            final = f"已完成图片和视频生成，视频产物 ID 为 {video['artifact_id']}。"
        elif task_type == "image_timeout":
            recovery_policy = "bounded_retry"
            final = f"图片服务首次超时，有限重试后已完成，产物 ID 为 {artifact['artifact_id']}。"
        elif task_type == "video_timeout":
            recovery_policy = "bounded_retry"
            video = add_video(
                messages,
                artifact["artifact_id"],
                duration_seconds=5,
                fail_first=True,
            )
            final = f"视频服务首次超时，有限重试后已完成，视频产物 ID 为 {video['artifact_id']}。"
        elif task_type == "video_repair":
            recovery_policy = "parameter_repair"
            video = add_video(
                messages,
                artifact["artifact_id"],
                duration_seconds=spec["duration_seconds"],
                invalid_first=True,
            )
            final = f"已修复视频时长参数并完成生成，产物 ID 为 {video['artifact_id']}。"
        else:
            raise ValueError(task_type)

    messages.append({"role": "assistant", "content": final})
    return {
        "id": f"trace_v2_{index:04d}",
        "task_type": task_type,
        "messages": messages,
        "final_state": final_state,
        "source": "deterministic_mock_executor_v2",
        "constraints": {
            "style": spec["style"],
            "aspect_ratio": spec["aspect_ratio"],
            "palette": spec["palette"],
            "duration_seconds": spec["duration_seconds"],
            "recovery_policy": recovery_policy,
        },
        "validation": {
            "tools_executed": task_type not in {"clarification", "termination"},
            "side_effect_backend": "mock",
            "review_required": True,
        },
    }


def main() -> None:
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
        for _ in range(count):
            records.append(make_record(index, task_type))
            index += 1

    unique_requests = {
        (record["task_type"], next(m["content"] for m in record["messages"] if m["role"] == "user"))
        for record in records
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    report = {
        "total": len(records),
        "unique_task_requests": len(unique_requests),
        "duplicate_task_requests": len(records) - len(unique_requests),
        "task_counts": dict(Counter(record["task_type"] for record in records)),
        "output": str(OUTPUT),
        "note": "Request constraints are propagated into tool arguments; run semantic audit before SFT.",
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
