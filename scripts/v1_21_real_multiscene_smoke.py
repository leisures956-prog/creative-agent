
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from creative_agent.article_video.scene_planner import (
    build_article_video_plan,
)
from creative_agent.tools.wan_t2i_tools import WanT2ITool
from creative_agent.tools.wan_tools import WanI2VTool


def main():
    project = Path(__file__).resolve().parents[1]

    case_path = project / (
        "data/benchmark/article_video/v1_21/"
        "real_multiscene_cases.jsonl"
    )
    case = json.loads(
        case_path.read_text(encoding="utf-8").splitlines()[0]
    )

    plan = build_article_video_plan(
        article_text=case["article_text"],
        duration_sec=case["duration_sec"],
        required_entities=case["required_entities"],
        language=case["constraints"]["language"],
    )

    t2i = WanT2ITool.from_env()
    i2v = WanI2VTool.from_env()

    segments = []

    for scene in plan.scenes:
        image_result = t2i.run(
            prompt=scene.prompt,
            aspect_ratio="16:9",
        )
        image = image_result.data

        try:
            video_result = i2v.run(
                image_ref=image["uri"],
                duration_seconds=5,
                motion="slow camera push-in",
                output_format="mp4",
                prompt=scene.prompt,
            )
        except TypeError:
            video_result = i2v.run(
                image_ref=image["uri"],
                duration_seconds=5,
                motion="slow camera push-in",
                output_format="mp4",
            )

        video = video_result.data

        image_path = Path(image["uri"])
        video_path = Path(video["uri"])

        segments.append(
            {
                "scene_index": scene.index,
                "scene_text": scene.text,
                "planned_duration_sec": scene.duration_sec,
                "prompt": scene.prompt,
                "image": image,
                "video": video,
                "image_exists": image_path.is_file(),
                "video_exists": video_path.is_file(),
            }
        )

    assembled_video = None
    ffmpeg = shutil.which("ffmpeg")

    if ffmpeg and segments:
        concat_file = project / "results/v1.21/concat.txt"
        output_video = project / "results/v1.21/article_video_assembled.mp4"

        lines = [
            f"file '{Path(row['video']['uri']).resolve()}'"
            for row in segments
        ]
        concat_file.write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
        )

        completed = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-c",
                "copy",
                str(output_video),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )

        if completed.returncode == 0 and output_video.is_file():
            assembled_video = str(output_video)

    report = {
        "version": "v1.21",
        "case_id": case["id"],
        "planned_scene_count": len(plan.scenes),
        "generated_scene_count": len(segments),
        "all_real_images": all(
            row["image"].get("real_generation") is True
            for row in segments
        ),
        "all_real_videos": all(
            row["video"].get("real_generation") is True
            for row in segments
        ),
        "assembled_video": assembled_video,
        "segments": segments,
        "note": (
            "Real article-to-multiscene T2I-I2V smoke. "
            "Manual visual review is required."
        ),
    }

    output = project / "results/v1.21/real_multiscene_smoke.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("saved:", output)


if __name__ == "__main__":
    main()
