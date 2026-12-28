from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_sft_traces import make_record  # noqa: E402


OUTPUT = PROJECT_ROOT / "data/sft/raw/creative_tool_traces_v1.jsonl"
REPORT = PROJECT_ROOT / "results/v2.0/sft_trace_build_v1.json"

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


def request_for(task_type: str, index: int) -> str:
    style = STYLES[index % len(STYLES)]
    subject = SUBJECTS[(index * 3) % len(SUBJECTS)]
    palette = PALETTES[(index * 7) % len(PALETTES)]
    ratio = RATIOS[index % len(RATIOS)]

    if task_type == "poster":
        return (
            f"参考图主体是{subject}，请制作一张{style}风格的宣传海报，"
            f"采用{palette}配色，画幅比例为{ratio}，保留主体和关键文字。"
        )
    if task_type == "video":
        return (
            f"参考图主体是{subject}，先制作一张{style}风格海报，"
            f"采用{palette}配色和{ratio}比例，再生成5秒宣传视频。"
        )
    if task_type == "image_timeout":
        return (
            f"为{subject}生成{style}风格图片，配色为{palette}，比例为{ratio}；"
            "图片服务超时时请有限重试，不能重复无限提交。"
        )
    if task_type == "video_timeout":
        return (
            f"为{subject}生成{style}风格海报后制作视频，配色为{palette}，"
            "视频服务超时时先确认任务状态，再决定是否重试。"
        )
    if task_type == "video_repair":
        duration = 11 + (index % 8)
        return (
            f"为{subject}生成{style}风格图片后制作视频，要求初始时长参数为{duration}秒，"
            "如果超出工具限制，请自动修复为合法时长。"
        )
    if task_type == "clarification":
        return f"请把{subject}做成视频，但我还没有上传参考图，也没有说明视频时长。"
    if task_type == "termination":
        return f"请为{subject}调用生成服务，但当前任务没有可用的服务凭证。"
    raise ValueError(task_type)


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
            records.append(
                make_record(
                    index=index,
                    task_type=task_type,
                    request=request_for(task_type, index),
                    reference=f"reference_{index:04d}.png",
                )
            )
            index += 1

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    report = {
        "total": len(records),
        "unique_requests": len({record["messages"][1]["content"] for record in records}),
        "task_counts": dict(Counter(record["task_type"] for record in records)),
        "output": str(OUTPUT),
        "note": "Varied request, subject, style, palette, ratio and reference fields; validate before SFT.",
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
