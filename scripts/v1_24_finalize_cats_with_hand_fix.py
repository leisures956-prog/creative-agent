from __future__ import annotations

import json
import subprocess
from pathlib import Path

from creative_agent.article_video.v1_24.continuity import (
    ContinuityAnchor,
    build_continuity_prompt,
)
from creative_agent.tools.wan_tools import WanI2VTool


def extract_last_frame(video_path: Path, frame_path: Path) -> None:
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


def concat_videos(
    video_paths: list[Path],
    output_path: Path,
) -> None:
    file_list = output_path.parent / "concat_list.txt"

    file_list.write_text(
        "\n".join(
            f"file '{path}'"
            for path in video_paths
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
            str(file_list),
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
    final_dir = project / "results/v1.24/final"
    final_dir.mkdir(parents=True, exist_ok=True)

    continuity_report = json.loads(
        (
            project / "results/v1.24/"
            "v1_24_real_cats_continuity.json"
        ).read_text(encoding="utf-8")
    )

    hand_fix_report = json.loads(
        (
            project / "results/v1.24/hand_fix/"
            "hand_fix_smoke.json"
        ).read_text(encoding="utf-8")
    )

    scene0_video = Path(
        continuity_report["segments"][0]["video"]["uri"]
    )

    hand_fix_video = Path(
        hand_fix_report["video"]["uri"]
    )

    hand_fix_last_frame = final_dir / "scene_0001_last.png"
    extract_last_frame(hand_fix_video, hand_fix_last_frame)

    anchor = ContinuityAnchor.from_values(
        subject="两只虎斑猫",
        required_entities=[
            "虎斑猫",
            "粉色沙发",
            "主人",
        ],
    )

    prompt = build_continuity_prompt(
        "猫咪在阳光下睁开眼睛并伸展身体",
        anchor,
        previous_frame_ref=str(hand_fix_last_frame),
    )

    i2v = WanI2VTool.from_env()

    try:
        video_result = i2v.run(
            image_ref=str(hand_fix_last_frame),
            duration_seconds=5,
            motion="slow and subtle cat stretching, static camera",
            output_format="mp4",
            prompt=prompt,
        )
    except TypeError:
        video_result = i2v.run(
            image_ref=str(hand_fix_last_frame),
            duration_seconds=5,
            motion="slow and subtle cat stretching, static camera",
            output_format="mp4",
        )

    scene2_video = Path(video_result.data["uri"])

    final_video = final_dir / "cats_story_v1_24_final.mp4"

    concat_videos(
        [
            scene0_video,
            hand_fix_video,
            scene2_video,
        ],
        final_video,
    )

    result = {
        "version": "v1.24",
        "mode": "real_wan2_1_hand_fix_final_assembly",
        "case_id": "cats_story",
        "segments": [
            str(scene0_video),
            str(hand_fix_video),
            str(scene2_video),
        ],
        "assembled_video": str(final_video),
        "scene2_real_generation": video_result.data.get(
            "real_generation",
            False,
        ),
        "note": (
            "Scene 2 uses the hand-fix video; "
            "scene 3 is regenerated from its last frame."
        ),
    }

    report_path = final_dir / "cats_story_v1_24_final.json"
    report_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("saved:", report_path)


if __name__ == "__main__":
    main()
