from __future__ import annotations

import json
import subprocess
from pathlib import Path

from creative_agent.article_video.scene_planner import (
    build_article_video_plan,
)
from creative_agent.article_video.v1_24.continuity import (
    ContinuityAnchor,
    build_continuity_prompt,
)
from creative_agent.tools.wan_t2i_tools import WanT2ITool
from creative_agent.tools.wan_tools import WanI2VTool


def extract_last_frame(video_path: Path, frame_path: Path) -> None:
    frame_path.parent.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-sseof",
            "-0.1",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            str(frame_path),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def concat_videos(video_paths: list[Path], output_path: Path) -> None:
    concat_list = output_path.parent / "concat_list.txt"

    concat_list.write_text(
        "\n".join(
            f"file '{video_path}'"
            for video_path in video_paths
        )
        + "\n",
        encoding="utf-8",
    )

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(output_path),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def main() -> None:
    project = Path(__file__).resolve().parents[1]

    output_dir = project / "results/v1.24"
    frame_dir = output_dir / "frames"
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_dir.mkdir(parents=True, exist_ok=True)

    article_text = (
        "两只虎斑猫躺在粉色沙发上休息。"
        "主人走近沙发并轻轻抚摸猫咪。"
        "猫咪在阳光下睁开眼睛并伸展身体。"
    )

    required_entities = [
        "虎斑猫",
        "粉色沙发",
        "主人",
    ]

    plan = build_article_video_plan(
        article_text=article_text,
        duration_sec=15,
        required_entities=required_entities,
        language="zh-CN",
    )

    anchor = ContinuityAnchor.from_values(
        subject="两只虎斑猫",
        required_entities=required_entities,
    )

    t2i = WanT2ITool.from_env()
    i2v = WanI2VTool.from_env()

    first_prompt = build_continuity_prompt(
        plan.scenes[0].text,
        anchor,
    )

    image_result = t2i.run(
        prompt=first_prompt,
        aspect_ratio="16:9",
    )

    anchor_image = Path(image_result.data["uri"])
    current_image = anchor_image

    segments = []
    video_paths = []

    for scene in plan.scenes:
        previous_frame = None

        if scene.index > 0:
            previous_frame = frame_dir / (
                f"scene_{scene.index - 1:04d}_last.png"
            )

        prompt = build_continuity_prompt(
            scene.text,
            anchor,
            previous_frame_ref=(
                str(previous_frame)
                if previous_frame is not None
                else None
            ),
        )

        try:
            video_result = i2v.run(
                image_ref=str(current_image),
                duration_seconds=5,
                motion="slow camera push-in",
                output_format="mp4",
                prompt=prompt,
            )
        except TypeError:
            video_result = i2v.run(
                image_ref=str(current_image),
                duration_seconds=5,
                motion="slow camera push-in",
                output_format="mp4",
            )

        video = video_result.data
        video_path = Path(video["uri"])

        next_frame = frame_dir / (
            f"scene_{scene.index:04d}_last.png"
        )
        extract_last_frame(video_path, next_frame)

        segments.append(
            {
                "scene_index": scene.index,
                "scene_text": scene.text,
                "prompt": prompt,
                "source_image": str(current_image),
                "video": video,
                "last_frame": str(next_frame),
            }
        )

        video_paths.append(video_path)
        current_image = next_frame

    assembled = output_dir / "cats_story_continuity.mp4"
    concat_videos(video_paths, assembled)

    result = {
        "version": "v1.24",
        "mode": "real_wan2_1_continuity_chain",
        "case_id": "cats_story",
        "planned_scene_count": len(plan.scenes),
        "generated_scene_count": len(segments),
        "anchor_image": str(anchor_image),
        "segments": segments,
        "assembled_video": str(assembled),
        "all_real_videos": all(
            item["video"].get("real_generation", False)
            for item in segments
        ),
        "note": (
            "Each scene uses the previous scene's last frame "
            "as the next scene input."
        ),
    }

    report_path = output_dir / "v1_24_real_cats_continuity.json"
    report_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("saved:", report_path)


if __name__ == "__main__":
    main()
