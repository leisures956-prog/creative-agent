
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

from creative_agent.article_video.scene_planner import (
    build_article_video_plan,
)
from creative_agent.tools.wan_t2i_tools import WanT2ITool
from creative_agent.tools.wan_tools import WanI2VTool


def assemble_videos(project: Path, case_id: str, videos: list[str]):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not videos:
        return None

    output_dir = project / "results/v1.23/assembled"
    output_dir.mkdir(parents=True, exist_ok=True)

    concat_file = output_dir / f"{case_id}.concat.txt"
    output_video = output_dir / f"{case_id}.mp4"

    concat_file.write_text(
        "\n".join(
            f"file '{Path(video).resolve()}'"
            for video in videos
        ) + "\n",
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
        return str(output_video)

    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-cases", type=int, default=1)
    args = parser.parse_args()

    project = Path(__file__).resolve().parents[1]
    case_path = project / (
        "data/benchmark/article_video/v1_23/"
        "real_multiscene_cases.jsonl"
    )

    cases = [
        json.loads(line)
        for line in case_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ][:args.max_cases]

    t2i = WanT2ITool.from_env()
    i2v = WanI2VTool.from_env()

    rows = []

    for case in cases:
        started = time.perf_counter()

        try:
            plan = build_article_video_plan(
                article_text=case["article_text"],
                duration_sec=case["duration_sec"],
                required_entities=case["required_entities"],
                language="zh-CN",
            )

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

                segments.append(
                    {
                        "scene_index": scene.index,
                        "scene_text": scene.text,
                        "planned_duration_sec": scene.duration_sec,
                        "prompt": scene.prompt,
                        "image": image,
                        "video": video,
                        "image_exists": Path(
                            image["uri"]
                        ).is_file(),
                        "video_exists": Path(
                            video["uri"]
                        ).is_file(),
                    }
                )

            assembled = assemble_videos(
                project,
                case["id"],
                [row["video"]["uri"] for row in segments],
            )

            real_images = sum(
                row["image"].get("real_generation") is True
                for row in segments
            )
            real_videos = sum(
                row["video"].get("real_generation") is True
                for row in segments
            )

            rows.append(
                {
                    "id": case["id"],
                    "ok": (
                        len(segments) == len(plan.scenes)
                        and real_images == len(plan.scenes)
                        and real_videos == len(plan.scenes)
                        and assembled is not None
                    ),
                    "elapsed_sec": round(
                        time.perf_counter() - started,
                        2,
                    ),
                    "planned_scene_count": len(plan.scenes),
                    "generated_scene_count": len(segments),
                    "real_image_count": real_images,
                    "real_video_count": real_videos,
                    "assembled_video": assembled,
                    "segments": segments,
                }
            )

        except Exception as exc:
            rows.append(
                {
                    "id": case["id"],
                    "ok": False,
                    "elapsed_sec": round(
                        time.perf_counter() - started,
                        2,
                    ),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    planned = sum(row.get("planned_scene_count", 0) for row in rows)
    generated = sum(row.get("generated_scene_count", 0) for row in rows)
    real_images = sum(row.get("real_image_count", 0) for row in rows)
    real_videos = sum(row.get("real_video_count", 0) for row in rows)
    completed = sum(row.get("ok") is True for row in rows)
    assembled = sum(
        bool(row.get("assembled_video"))
        for row in rows
    )

    report = {
        "version": "v1.23",
        "cases": len(rows),
        "completed_articles": completed,
        "article_completion_rate": (
            completed / len(rows) if rows else 0.0
        ),
        "planned_scenes": planned,
        "generated_scenes": generated,
        "scene_completion_rate": (
            generated / planned if planned else 0.0
        ),
        "real_image_count": real_images,
        "real_image_rate": (
            real_images / planned if planned else 0.0
        ),
        "real_video_count": real_videos,
        "real_video_rate": (
            real_videos / planned if planned else 0.0
        ),
        "assembled_video_count": assembled,
        "assembly_rate": (
            assembled / len(rows) if rows else 0.0
        ),
        "rows": rows,
        "note": (
            "Real article-to-multiscene Wan2.1 benchmark. "
            "Manual visual review is required."
        ),
    }

    output = project / (
        "results/v1.23/"
        "v1_23_real_multiscene_benchmark.json"
    )
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps({
        key: value
        for key, value in report.items()
        if key != "rows"
    }, ensure_ascii=False, indent=2))
    print("saved:", output)


if __name__ == "__main__":
    main()
