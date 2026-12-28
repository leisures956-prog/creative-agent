
from __future__ import annotations

import json
from pathlib import Path

from creative_agent.tools.wan_t2i_tools import WanT2ITool
from creative_agent.tools.wan_tools import WanI2VTool


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    output = project / "results/v1.24/hand_fix"

    image_prompt = (
        "两只虎斑猫躺在粉色沙发上，"
        "主人从画面右侧伸出一只自然的成人手，"
        "只有一只手，五指清晰，手腕和手臂结构正确，"
        "手掌轻轻放在其中一只猫的头部，"
        "手部只占画面较小区域，固定机位，"
        "保持猫咪和粉色沙发清晰稳定；"
        "不要多余手指，不要手指融合，不要扭曲手腕，"
        "不要文字、字幕或乱码。"
    )

    video_prompt = (
        "固定机位，主人用这一只手轻轻抚摸猫咪一次，"
        "动作幅度很小，手指自然弯曲，"
        "保持五指、手腕、猫咪数量、猫咪外观和粉色沙发不变；"
        "不要手部形变，不要额外手指，不要手指融合，"
        "不要文字、字幕或乱码。"
    )

    t2i = WanT2ITool.from_env()
    i2v = WanI2VTool.from_env()

    image_result = t2i.run(
        prompt=image_prompt,
        aspect_ratio="16:9",
    )
    image = image_result.data

    try:
        video_result = i2v.run(
            image_ref=image["uri"],
            duration_seconds=5,
            motion="very small hand movement, static camera",
            output_format="mp4",
            prompt=video_prompt,
        )
    except TypeError:
        video_result = i2v.run(
            image_ref=image["uri"],
            duration_seconds=5,
            motion="very small hand movement, static camera",
            output_format="mp4",
        )

    result = {
        "version": "v1.24",
        "mode": "real_wan2_1_hand_fix_smoke",
        "image_prompt": image_prompt,
        "video_prompt": video_prompt,
        "image": image,
        "video": video_result.data,
        "note": (
            "Targeted hand-deformation experiment for scene 2; "
            "manual visual review is required."
        ),
    }

    report = output / "hand_fix_smoke.json"
    report.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("saved:", report)


if __name__ == "__main__":
    main()
